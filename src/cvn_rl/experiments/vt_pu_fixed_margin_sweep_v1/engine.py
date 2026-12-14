"""Prepare/run 300 new frozen evaluations and combine 150 signed lambda1 records."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from copy import deepcopy
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np
import pandas as pd

from cvn_rl.experiments.vt_pu_fixed_margin_joint_v1 import engine as prior
from cvn_rl.experiments.vt_pu_reference120_extension_v1.core import compare_replay
from cvn_rl.experiments.vt_pu_joint_protection_pilot_v1.environment import trace_with_cap
from cvn_rl.experiments.vt_pu_joint_protection_pilot_v1.protection import effective_report_age
from cvn_rl.simulation.revision_physics_spec import read_json, file_hash, digest, array_hash
from .core import fixed_scaled_bundle, FIXED_KAPPA, CAP_KEYS, pooled_contrast, paired_macro

parent = prior.parent
ROOT = parent.ROOT
CONFIG = ROOT / 'configs/r2_r02c01_r05c03_vt_pu_fixed_margin_sweep_v1.json'
CONTRACT = parent.DOC / 'design/fixed_margin_sweep_contract_20261104.md'
METRICS = prior.METRICS


def context():
    previous = prior.context()
    frozen = parent.read(previous, previous['root']/'protocol_frozen.json')
    analysis = parent.read(previous, previous['root']/'analysis_manifest.json')
    verified = parent.read(previous, previous['root']/'verification.json')
    parent.original.verify_files(analysis['outputs'])
    if not verified['passed'] or verified['episodes'] != 150 or verified['fixed_kappa'] != FIXED_KAPPA:
        raise ValueError('Verified original lambda1 fixed-margin evaluation required')
    c = read_json(CONFIG)
    expected = [dict(point_id=f'joint_{s}_fixed_x{k}', source_condition=cid, factor=k,
        baseline_point_id=f'joint_{s}_x{k}', speed_kmh=s)
        for s,cid in [(60,'joint_margin_2'),(120,'high120_joint_margin_2')] for k in [2,4]]
    if (c['version'] != 'vt_pu_fixed_margin_sweep_v1' or c['fixed_base_kappa'] != FIXED_KAPPA
        or c['new_factors'] != [2,4] or c['combined_factors'] != [1,2,4]
        or c['points'] != expected or c['policy_seeds'] != [1,3,5]
        or c['evaluation_seeds'] != list(range(860101,860126))
        or (c['warmup_slots'],c['scored_slots'],c['service_min_bits'],c['workers'],
            c['bootstrap_seed'],c['bootstrap_draws']) != (500,5000,3200,3,20261015,10000)):
        raise ValueError('Authorized lambda2/4 extension differs')
    protected = {**previous['protected'],**previous['sources'],**frozen['prepared_files'],**analysis['outputs']}
    for name in ['protocol_frozen.json','analysis_manifest.json','verification.json','pilot.json']:
        path=previous['root']/name; protected[str(path)]=file_hash(path)
    for folder in ['episodes','pilot']:
        for path in sorted((previous['root']/folder).glob('*.json')):
            protected[str(path)]=file_hash(path)
    sources={str(path):file_hash(path) for path in [CONFIG,CONTRACT,
        ROOT/'scripts/vt_pu_fixed_margin_sweep_v1.py',ROOT/'scripts/monitor_vt_pu_fixed_margin_sweep_v1.ps1',
        ROOT/'tests/test_vt_pu_fixed_margin_sweep_v1.py',*sorted(Path(__file__).parent.glob('*.py'))]}
    config=deepcopy(previous['config']);config.update(c)
    root=ROOT/c['output_root']/'full25'
    if root != ROOT/'results/revision_round2/r2_r02c01_r05c03_vt_pu_fixed_margin_sweep_v1/full25':
        raise ValueError('Isolated output root required')
    ctx={**previous,'fixed_parent':previous,'config':config,'root':root,'sources':sources,'protected':protected}
    ctx['signature']=digest(dict(config=config,sources=sources,protected=protected,
        parent_fixed_signature=previous['signature'],purpose='Only new lambda2/4; reuse lambda1 without rerunning'))
    parent.check(ctx)
    return ctx


def progress(ctx,status,**kwargs):
    count=len(list((ctx['root']/'episodes').glob('*.json')))
    parent.progress(ctx,status,count,new_completed=count,new_total=300,reused_lambda1=150,
                    combined_completed=count+150,combined_total=450,**kwargs)


def sweep_case(ctx,point,seed):
    age_bundle,trace,age_margins=parent.case(ctx,point,seed)
    b,margins=fixed_scaled_bundle(age_bundle,point['factor'],ctx['parameters']['p_max_mw'])
    a=age_bundle.arrays
    for key in set(a)-CAP_KEYS:
        if b.arrays[key] is not a[key]:raise AssertionError(f'Non-cap array changed: {key}')
    fixed_trace=trace_with_cap(trace,b)
    trace_keys=[k for k,v in vars(trace).items() if isinstance(v,np.ndarray)
                and k not in ['power_cap','transmit_power_cap_mw']]
    if any(getattr(fixed_trace,k) is not getattr(trace,k) for k in trace_keys):
        raise AssertionError('Non-cap guidance changed')
    start=ctx['config']['warmup_slots'];factor=point['factor']
    age=effective_report_age(a,b.slots)[start:]
    if (age.min(),age.max()) != (100,199):raise AssertionError('Wrong Joint age')
    if not np.all(age_margins[start:]==ctx['parameters']['age_margins'][1]*factor):
        raise AssertionError('Wrong paired age margin multiplier')
    effective=FIXED_KAPPA*factor
    expected=np.minimum(1.,a['pu_tolerance_mw'][:,None,:]/(effective*a['gain_pu_estimated']))
    np.testing.assert_array_equal(b.arrays['cap_mw'],expected)
    if not np.all(margins==effective):raise AssertionError('Margin must be constant throughout episode')
    audit=dict(source_condition=point['source_condition'],evaluation_seed=seed,factor=factor,
        old_physical_hash=age_bundle.physical_hash(),fixed_physical_hash=b.physical_hash(),
        non_cap_array_hash=array_hash({k:a[k] for k in sorted(set(a)-CAP_KEYS)}),
        unchanged_guidance_hash=array_hash({k:getattr(trace,k) for k in trace_keys}),
        true_vt_pu_gain_hash=array_hash({'gain_pu_true':a['gain_pu_true']}),
        estimated_vt_pu_gain_hash=array_hash({'gain_pu_estimated':a['gain_pu_estimated']}),
        only_cap_arrays_replaced=True,only_cap_trace_fields_replaced=True,
        fixed_base_kappa=FIXED_KAPPA,effective_fixed_kappa=effective,
        parent_scored_kappa=float(age_margins[start]),scored_report_age_min_ms=100.,scored_report_age_max_ms=199.,
        fixed_during_warmup=True)
    return b,fixed_trace,margins,audit


def prepare(ctx):
    marker=ctx['root']/'protocol_frozen.json'
    if marker.exists():
        result=parent.read(ctx,marker);parent.original.verify_files(result['prepared_files'])
        parent.check(ctx);return result
    if not parent.read(ctx,ctx['root']/'validation.json')['passed']:raise ValueError('Validate first')
    previous=ctx['fixed_parent']
    policies=parent.read(previous,previous['root']/'retained_policies.json')
    parent.write(ctx,ctx['root']/'retained_policies.json',dict(policies=policies['policies'],
        parent_fixed_signature=previous['signature'],new_training_tasks=0))
    tasks=parent.tasks(ctx)
    if len(tasks)!=300 or len({t['task_id'] for t in tasks})!=300:raise AssertionError('Expected 300 new tasks')
    pd.DataFrame(tasks).to_csv(ctx['root']/'tasks.csv',index=False)
    reused=[]
    for task in parent.tasks(previous):
        path=previous['root']/'episodes'/f'{task["task_id"]}.json'
        old=parent.read(previous,path)
        reused.append(dict(source_task=task,source_path=str(path),sha256=file_hash(path),
            source_signature=previous['signature'],frozen_parameter_hash=old['frozen_parameter_hash']))
    parent.write(ctx,ctx['root']/'reused_lambda1_index.json',dict(records=reused,reused_records=150,new_episodes=0))
    paired=[]
    for task in tasks:
        point=next(p for p in ctx['config']['points'] if p['point_id']==task['point_id'])
        path=ctx['figure_parent']['root']/'episodes'/f'{point["baseline_point_id"]}_e{task["evaluation_seed"]}_p{task["policy_seed"]}.json'
        old=parent.read(ctx['figure_parent'],path)
        if not old['evaluation_parameters_frozen']:raise AssertionError('Parent evaluation learned')
        paired.append(dict(task_id=task['task_id'],paired_age_path=str(path),sha256=file_hash(path)))
    parent.write(ctx,ctx['root']/'paired_age_index.json',dict(records=paired,paired_records=300))
    # Read-only construction preflight: no agent is loaded and no episode is run.
    audits=[]
    for point in ctx['config']['points']:
        for seed in [ctx['seeds'][0],ctx['seeds'][-1]]:
            _,_,_,audit=sweep_case(ctx,point,seed);audits.append(audit)
    parent.write(ctx,ctx['root']/'preflight_cases.json',dict(passed=True,cases=audits,
        evaluation_episodes_executed=0,policy_training_tasks=0))
    names=['validation.json','retained_policies.json','tasks.csv','reused_lambda1_index.json',
           'paired_age_index.json','preflight_cases.json']
    prepared={str(ctx['root']/name):file_hash(ctx['root']/name) for name in names}
    parent.check(ctx)
    result=parent.write(ctx,marker,dict(new_evaluation_episodes=300,reused_lambda1_records=150,
        combined_fixed_records=450,paired_age_records=450,new_training_tasks=0,config=ctx['config'],
        sources=ctx['sources'],protected_files=ctx['protected'],prepared_files=prepared,
        preflight_only=True,parent_fixed_signature=previous['signature'],
        definition='fixed kappa = 11.859232487307075 times lambda, constant during warmup and scoring',
        interval_scope='paired whole-training-seed bootstrap; three policies, fixed reused 25-trace pool',
        limitations='Frozen-rule evaluation; no matched retraining; Joint is multifactor; not independent confirmation'))
    progress(ctx,'prepared',evaluation_started=False)
    return result


def save_episode(ctx,agent,task):
    path=ctx['root']/'episodes'/f'{task["task_id"]}.json'
    kappa=FIXED_KAPPA*task['factor']
    if path.exists():
        old=parent.read(ctx,path)
        if old['task']!=task or old['effective_fixed_kappa']!=kappa:raise ValueError('Resume identity mismatch')
        return False
    point=next(p for p in ctx['config']['points'] if p['point_id']==task['point_id'])
    b,trace,margins,audit=sweep_case(ctx,point,task['evaluation_seed'])
    result=parent.service.evaluate_episode(ctx,agent,b,trace,margins,'service_3200b')
    paired_path=ctx['figure_parent']['root']/'episodes'/f'{point["baseline_point_id"]}_e{task["evaluation_seed"]}_p{task["policy_seed"]}.json'
    old=parent.read(ctx['figure_parent'],paired_path)
    if old['frozen_parameter_hash']!=result['frozen_parameter_hash']:raise AssertionError('Paired policy differs')
    parent.write(ctx,path,{**result,'task':task,'source_condition':point['source_condition'],
        'effective_margin_min':float(margins.min()),'effective_margin_max':float(margins.max()),
        'fixed_base_kappa':FIXED_KAPPA,'effective_fixed_kappa':kappa,'case_audit':audit,
        'independent_confirmation':False,'paired_parent_episode':str(paired_path),'paired_parent_sha256':file_hash(paired_path)})
    line=f'p{task["policy_seed"]} {task["task_id"]} {result["wall_seconds"]:.2f}s'
    print(line,flush=True)
    with (ctx['root']/f'worker_p{task["policy_seed"]}.log').open('a',encoding='utf-8') as f:f.write(line+'\n')
    return True


def worker(args):
    ctx,seed,pilot_mode=args
    agent=parent.upstream.load_reference(ctx['parent'],seed,False)
    if pilot_mode:
        # lambda1 delegates to exactly the original cap builder, and is replayed only for validation.
        for original in ctx['fixed_parent']['config']['points']:
            output=ctx['root']/'pilot'/f'replay_fixed_{original["speed_kmh"]}_p{seed}.json'
            if output.exists():parent.read(ctx,output);continue
            point={**original,'factor':1}
            b,tr,margins,_=sweep_case(ctx,point,ctx['seeds'][0])
            result=parent.service.evaluate_episode(ctx,agent,b,tr,margins,'service_3200b')
            path=ctx['fixed_parent']['root']/'episodes'/f'{original["point_id"]}_e{ctx["seeds"][0]}_p{seed}.json'
            old=parent.read(ctx['fixed_parent'],path)
            matched=compare_replay(old,result)
            if matched<80:raise AssertionError('Insufficient parent replay fields')
            parent.write(ctx,output,dict(passed=True,matched_numeric_fields=matched,
                source_record=str(path),source_sha256=file_hash(path),**result))
            print(f'REPLAY fixed lambda1 speed{original["speed_kmh"]} p{seed}: {matched} fields and all trajectories match',flush=True)
    rows=[t for t in parent.tasks(ctx) if t['policy_seed']==seed and
          (not pilot_mode or t['evaluation_seed']==ctx['seeds'][0])]
    count=0
    for task in rows:
        count+=int(save_episode(ctx,agent,task))
        done=sum((ctx['root']/'episodes'/f'{t["task_id"]}.json').exists()
                 for t in parent.tasks(ctx) if t['policy_seed']==seed)
        parent.write_json(ctx['root']/f'progress_p{seed}.json',dict(policy_seed=seed,completed=done,total=100,current=task['task_id']))
    return dict(policy_seed=seed,new_formal_episodes=count)


def pool(ctx,pilot_mode):
    started=time.perf_counter();results=[]
    with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context('spawn')) as executor:
        pending={executor.submit(worker,(ctx,s,pilot_mode)) for s in ctx['config']['policy_seeds']}
        while pending:
            done,pending=wait(pending,timeout=10,return_when=FIRST_COMPLETED)
            for future in done:results.append(future.result())
            progress(ctx,'pilot' if pilot_mode else 'running',elapsed_seconds=time.perf_counter()-started)
    return results


def pilot(ctx):
    prepare(ctx);path=ctx['root']/'pilot.json'
    if path.exists():return parent.read(ctx,path)
    results=pool(ctx,True);parent.check(ctx)
    return parent.write(ctx,path,dict(passed=True,parent_fixed_lambda1_replays=6,
        new_pilot_episodes=12,pilot_included_in_300=True,worker_results=results))


def combined_frames(ctx):
    fresh=parent.frame(ctx)
    fresh['record_origin']='new_lambda2_4'
    fresh['source_record']=[str(ctx['root']/'episodes'/f'{x}.json') for x in fresh.task_id]
    old=parent.frame(ctx['fixed_parent'])
    old_age=prior.paired_data(ctx['fixed_parent'],old)
    fresh_age=prior.paired_data(ctx,fresh)
    old['record_origin']='reused_lambda1'
    old['source_record']=[str(ctx['fixed_parent']['root']/'episodes'/f'{x}.json') for x in old.task_id]
    for frame in [fresh,fresh_age,old,old_age]:
        frame['source_task_id']=frame.task_id
        frame['speed_kmh']=frame.source_condition.map({'joint_margin_2':60,'high120_joint_margin_2':120})
        if frame.speed_kmh.isna().any():raise AssertionError('Unknown source environment')
        frame['point_id']=[f'joint_{s}_fixed_x{k}' for s,k in zip(frame.speed_kmh,frame.factor)]
    fixed=pd.concat([old,fresh],ignore_index=True)
    age=pd.concat([old_age,fresh_age],ignore_index=True)
    keys=['point_id','policy_seed','evaluation_seed']
    if len(fixed)!=450 or len(age)!=450 or fixed.duplicated(keys).any() or age.duplicated(keys).any():
        raise AssertionError('Combined 450-record grids are incomplete/duplicated')
    if set(map(tuple,fixed[keys].to_numpy()))!=set(map(tuple,age[keys].to_numpy())):
        raise AssertionError('Combined pairs differ')
    return fresh,fixed,age


def report(ctx):
    parent.report(ctx)
    fresh,fixed,age=combined_frames(ctx)
    folder=ctx['root']/'tables'
    fixed.to_csv(folder/'episode_metrics_combined.csv',index=False)
    age.to_csv(folder/'paired_age_binned_combined.csv',index=False)
    draws=np.random.default_rng(ctx['config']['bootstrap_seed']).integers(0,3,(ctx['config']['bootstrap_draws'],3))
    summaries=[];comparisons=[];plot=[];deltas=[]
    for speed in [60,120]:
        for factor in [1,2,4]:
            pid=f'joint_{speed}_fixed_x{factor}'
            f=fixed[fixed.point_id==pid].sort_values(['policy_seed','evaluation_seed'])
            a=age[age.point_id==pid].sort_values(['policy_seed','evaluation_seed'])
            matrix=lambda frame,m:frame.pivot(index='policy_seed',columns='evaluation_seed',values=m).reindex(
                index=[1,3,5],columns=ctx['seeds']).to_numpy(dtype=float)
            for rule,frame in [('fixed_base',f),('age_binned',a)]:
                row=dict(speed_kmh=speed,factor=factor,margin_rule=rule,episodes=len(frame),
                    **{m:float(frame[m].mean(skipna=False)) for m in METRICS})
                for m in ['ul_interference_count','ul_active_channel_slots','ol_interference_count','busy_channel_slots']:
                    row[m+'_sum']=int(frame[m].sum())
                den=frame.ul_active_channel_slots.sum()
                row['pooled_ul_active_risk']=float(frame.ul_interference_count.sum()/den) if den else None
                row['mean_scored_margin']=float(frame.mean_margin.mean())
                summaries.append(row)
                for metric in ['goodput_mbps','per_vt_goodput_mbps','plr','pu_active_interference_rate','underlay_transmissions']:
                    stats=parent.summarize(matrix(frame,metric),draws)
                    plot.append(dict(point_id=pid,speed_kmh=speed,factor=factor,margin_rule=rule,metric=metric,**stats))
                stats=parent.summarize(matrix(frame,'underlay_active_interference_rate'),draws,
                    matrix(frame,'ul_interference_count'),matrix(frame,'ul_active_channel_slots'))
                plot.append(dict(point_id=pid,speed_kmh=speed,factor=factor,margin_rule=rule,
                    metric='pooled_ul_active_risk',**stats))
            for metric in METRICS:
                result=paired_macro(matrix(f,metric),matrix(a,metric),draws)
                comparisons.append(dict(speed_kmh=speed,factor=factor,metric=metric,
                    contrast='fixed_base minus age_binned',estimand='paired episode macro; whole-policy bootstrap',**result))
            result=pooled_contrast(matrix(f,'ul_interference_count'),matrix(f,'ul_active_channel_slots'),
                matrix(a,'ul_interference_count'),matrix(a,'ul_active_channel_slots'),draws)
            comparisons.append(dict(speed_kmh=speed,factor=factor,metric='pooled_ul_active_risk',
                contrast='fixed_base minus age_binned',estimand='difference of pooled event/exposure ratios',**result))
            diff=f.set_index(['policy_seed','evaluation_seed'])[METRICS]-a.set_index(['policy_seed','evaluation_seed'])[METRICS]
            for (p,e),row in diff.iterrows():
                deltas.append(dict(speed_kmh=speed,factor=factor,policy_seed=p,evaluation_seed=e,
                    **{m+'_fixed_minus_age':row[m] for m in METRICS}))
    pd.DataFrame(summaries).to_csv(folder/'comparison_summary.csv',index=False)
    pd.DataFrame(comparisons).to_csv(folder/'paired_statistics.csv',index=False)
    pd.DataFrame(plot).to_csv(folder/'plot_statistics_combined.csv',index=False)
    pd.DataFrame(deltas).to_csv(folder/'paired_episode_deltas.csv',index=False)
    lines=['# Fixed-base Joint lambda sweep','',
        '300 new episodes (lambda2/4), 150 signed lambda1 records reused; no training.',
        'Fixed effective kappa = lambda * 11.859232487307075 throughout warmup and scoring.',
        'Paired age-binned controls use the same lambda and the frozen age table.', '',
        '| Speed | Lambda | Rule | Per-VT Mbps | PLR % | PU-active risk % | UL conditional risk % | UL TX / 5 s |',
        '|---|---|---|---:|---:|---:|---:|---:|']
    for s in summaries:
        risk='NA' if s['pooled_ul_active_risk'] is None else f"{s['pooled_ul_active_risk']*100:.5f}"
        lines.append(f"| {s['speed_kmh']} | {s['factor']} | {s['margin_rule']} | {s['per_vt_goodput_mbps']:.4f} | {s['plr']*100:.4f} | {s['pu_active_interference_rate']*100:.5f} | {risk} | {s['underlay_transmissions']:.2f} |")
    lines+=['','Risk denominators differ: PU-active risk is episode macro; UL risk is pooled events/exposures.',
        'No-exposure is NA. Intervals use only 3 training policies and the fixed reused 25-trace pool.',
        'Joint mixes position, delay, shadow and fading; this is not delay-only causal identification.',
        'All controller weights and other rules are frozen; no manuscript or old figure is changed.','']
    review=ctx['root']/'RESULTS_REVIEW.md';review.write_text('\n'.join(lines),encoding='utf-8')
    outputs={str(p):file_hash(p) for p in sorted(folder.glob('*.csv'))};outputs[str(review)]=file_hash(review)
    return parent.write(ctx,ctx['root']/'analysis_manifest.json',dict(passed=True,episodes=300,
        reused_lambda1_records=150,combined_fixed_records=450,paired_age_records=450,new_training_tasks=0,
        outputs=outputs,visual_qa_completed=False,figures_generated=False))


def verify(ctx):
    parent.verify(ctx)
    fresh,fixed,age=combined_frames(ctx)
    for task in parent.tasks(ctx):
        r=parent.read(ctx,ctx['root']/'episodes'/f'{task["task_id"]}.json')
        value=FIXED_KAPPA*task['factor']
        if r['effective_fixed_kappa']!=value or r['effective_margin_min']!=value or r['effective_margin_max']!=value:
            raise AssertionError('Fixed margin is not constant or uses the wrong multiplier')
        if not r['case_audit']['only_cap_arrays_replaced'] or not r['case_audit']['only_cap_trace_fields_replaced']:
            raise AssertionError('Unexpected input change')
    for s in [1,3,5]:
        for speed in [60,120]:
            if not parent.read(ctx,ctx['root']/'pilot'/f'replay_fixed_{speed}_p{s}.json')['passed']:
                raise AssertionError('Parent replay failed')
    if len(fresh)!=300 or len(fixed)!=450 or len(age)!=450:raise AssertionError('Incomplete result matrix')
    parent.check(ctx)
    return parent.write(ctx,ctx['root']/'verification.json',dict(passed=True,episodes=300,
        reused_lambda1_records=150,combined_fixed_records=450,paired_age_records=450,new_training_tasks=0,
        policies=3,evaluation_traces=25,parent_fixed_lambda1_replays=6,
        protected_files_unchanged=len(ctx['protected']),independent_confirmation=False,
        scientific_conclusion='Inspect paired risk and service changes; integrity is not a performance guarantee'))


def evaluate(ctx):
    prepare(ctx)
    if not parent.read(ctx,ctx['root']/'pilot.json')['passed']:raise ValueError('Pilot required')
    progress(ctx,'running');pool(ctx,False);parent.check(ctx)
    report(ctx);result=verify(ctx);progress(ctx,'evaluated')
    return result
