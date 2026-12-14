"""Read-only reuse of old physics/guidance; new frozen-policy evaluation records."""
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from datetime import datetime,timedelta,timezone
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np
import pandas as pd

from cvn_rl.experiments.vt_pu_augmentation_v1 import engine as upstream
from cvn_rl.experiments.vt_pu_service_training_v1 import engine as service
from cvn_rl.experiments.vt_pu_robustness_v1 import protocol as original
from cvn_rl.experiments.vt_pu_robustness_v1.scenarios import load_view
from cvn_rl.experiments.vt_pu_robustness_v1.guidance import configure_trace
from cvn_rl.experiments.vt_pu_recovery_pilot_v1.theta import causal_markov_theta,replace_theta
from cvn_rl.experiments.vt_pu_joint_protection_pilot_v1.environment import trace_with_cap
from cvn_rl.simulation.revision_physics_spec import read_json,write_json,file_hash,digest,array_hash
from .core import protected_bundle,summarize

ROOT=original.ROOT;DOC=original.DOC
CONFIG=ROOT/'configs/r2_r02c01_r05c03_vt_pu_current_figures_v1.json'
CONTRACT=DOC/'design/current_policy_figures_contract_20261015.md'


def context(pool='full25'):
    if pool not in ['full25','development3']:raise ValueError('unknown pool')
    c=read_json(CONFIG)
    if (c['policy_seeds']!=[1,3,5] or c['evaluation_seeds']!=list(range(860101,860126)) or len(c['points'])!=15
        or (c['warmup_slots'],c['scored_slots'],c['service_min_bits'],c['workers'])!=(500,5000,3200,3)):
        raise ValueError('fixed plotting evaluation matrix differs')
    old=upstream.context();verification=upstream.read(old,old['root']/'verification.json')
    if c['calibration_parameter_hash']!=old['parameters']['parameter_hash']:raise ValueError('retained calibration differs')
    if not verification['passed'] or verification['episodes']!=36:raise ValueError('augmentation review incomplete')
    frozen=upstream.read(old,old['root']/'protocol_frozen.json')
    analysis=upstream.read(old,old['root']/'analysis_manifest.json')
    protected={**old['protected'],**old['sources'],**frozen['prepared_files'],**analysis['outputs']}
    for name in ['protocol_frozen.json','analysis_manifest.json','verification.json','training_index.json']:
        p=old['root']/name;protected[str(p)]=file_hash(p)
    for t in upstream.evaluation_tasks(old['config']):
        p=old['root']/'episodes'/f'{t["task_id"]}.json';upstream.read(old,p);protected[str(p)]=file_hash(p)
    for t in upstream.training_tasks(old['config']):
        p=old['root']/'training'/t['task_id']/'result.json';r=upstream.read(old,p)
        protected[str(p)]=file_hash(p);protected.update(r['artifacts'])
    style_paths=[DOC/'results_review/underlay_exposure_and_mode_diagnostic.png',
        old['base']['root']/'figures/gain_position.pdf',old['base']['root']/'figures/margin_tradeoff.pdf']
    protected.update({str(p):file_hash(p) for p in style_paths})
    sources={str(p):file_hash(p) for p in [CONFIG,CONTRACT,ROOT/'scripts/vt_pu_current_figures_v1.py',
        ROOT/'tests/test_vt_pu_current_figures_v1.py',*sorted(Path(__file__).parent.glob('*.py'))]}
    seeds=c['evaluation_seeds'] if pool=='full25' else c['development_seeds']
    ctx=dict(config=c,parent=old,service=old['parent'],base=old['base'],parameters=old['parameters'],
        root=ROOT/c['output_root']/pool,pool=pool,seeds=seeds,sources=sources,protected=protected,
        signature=digest(dict(config=c,pool=pool,evaluation_seeds=seeds,sources=sources,protected_files=protected)))
    original.verify_files(sources);original.verify_files(protected);return ctx


def read(ctx,path):return original.signed_read(path,ctx)
def write(ctx,path,data):return original.signed_write(path,ctx,data)
def tasks(ctx):
    # First cover the three development traces across all plots, then expand.
    seeds=ctx['config']['development_seeds']+[s for s in ctx['seeds'] if s not in ctx['config']['development_seeds']]
    return [dict(task_id=f'{point["point_id"]}_e{e}_p{s}',point_id=point['point_id'],
        source_condition=point['source_condition'],factor=point['factor'],evaluation_seed=e,policy_seed=s)
        for e in seeds for point in ctx['config']['points'] for s in ctx['config']['policy_seeds']]
def check(ctx):
    original.verify_files(ctx['sources']);original.verify_files(ctx['protected'])
def progress(ctx,status,completed=0,**fields):
    write_json(ctx['root']/'progress.json',dict(status=status,completed=completed,total=len(tasks(ctx)),
        signature=ctx['signature'],pool=ctx['pool'],updated=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),**fields))


def prepare(ctx):
    marker=ctx['root']/'protocol_frozen.json'
    if marker.exists():r=read(ctx,marker);original.verify_files(r['prepared_files']);return r
    validation=read(ctx,ctx['root']/'validation.json')
    if not validation['passed']:raise ValueError('behavior validation required')
    policies=[]
    for seed in ctx['config']['policy_seeds']:
        r=upstream.reference_result(ctx['parent'],seed)
        policies.append(dict(policy_seed=seed,source_task=r['task'],checkpoint=r['checkpoints'][-1],
            train_slots=r['train_slots'],parameter_hash=r['final_parameter_hash']))
    write(ctx,ctx['root']/'retained_policies.json',dict(policies=policies,
        selected_by_author=True,selection='Reference-trained T_service; no augmentation; final 30000 steps',
        calibration_parameter_hash=ctx['parameters']['parameter_hash']))
    table=pd.DataFrame(tasks(ctx));table.to_csv(ctx['root']/'tasks.csv',index=False)
    prepared={str(ctx['root']/n):file_hash(ctx['root']/n) for n in ['validation.json','retained_policies.json','tasks.csv']}
    check(ctx)
    return write(ctx,marker,dict(episodes=len(table),new_training_tasks=0,policies=3,evaluation_traces=len(ctx['seeds']),
        prepared_files=prepared,sources=ctx['sources'],protected_files=ctx['protected'],
        margin_rule='kappa_effective = frozen calibrated age margin times factor 1/2/4; factor1 is retained strategy',
        statistical_scope='previously used common trace pool, not independent confirmation',
        rendering_source_separate=True))


def case(ctx,point,seed):
    condition=next(x for x in ctx['base']['config']['conditions'] if x['condition_id']==point['source_condition'])
    b=load_view(ctx['base'],condition,seed)
    tr=configure_trace(ctx['base'],b,condition['speed_kmh'],seed)
    tr=replace_theta(tr,causal_markov_theta(tr.occupancy,.2,.2,1,start_slot=50),{'source':'P2_frozen_rule'})
    cb,margins=protected_bundle(b,ctx['parameters'],point['factor'])
    tr=trace_with_cap(tr,cb)
    return cb,tr,margins


def run_policy(args):
    # Each process owns one policy; files are disjoint. No training occurs.
    ctx,seed,baseline_only=args
    agent=upstream.load_reference(ctx['parent'],seed,False)
    rows=[t for t in tasks(ctx) if t['policy_seed']==seed];times=[];cache=None
    if baseline_only:rows=[t for t in rows if t['point_id'] in ['reference_60_x1','joint_60_x1'] and t['evaluation_seed'] in ctx['config']['development_seeds']]
    for task in rows:
        path=ctx['root']/'episodes'/f'{task["task_id"]}.json'
        if path.exists():read(ctx,path);continue
        point=next(p for p in ctx['config']['points'] if p['point_id']==task['point_id'])
        key=(task['point_id'],task['evaluation_seed'])
        if cache!=key:b,tr,margins=case(ctx,point,task['evaluation_seed']);cache=key
        r=service.evaluate_episode(ctx,agent,b,tr,margins,'service_3200b')
        if task['point_id'] in ['reference_60_x1','joint_60_x1'] and task['evaluation_seed'] in ctx['config']['development_seeds']:
            upstream.compare_reference(ctx['parent'],dict(condition_id=task['source_condition'],
                evaluation_seed=task['evaluation_seed'],policy_seed=seed),r)
        write(ctx,path,{**r,'task':task,'source_condition':point['source_condition'],
            'effective_margin_min':float(margins.min()),'effective_margin_max':float(margins.max()),
            'independent_confirmation':False})
        times.append(r['wall_seconds'])
        line=f'p{seed} {task["task_id"]} {r["wall_seconds"]:.2f}s'
        with (ctx['root']/f'worker_p{seed}.log').open('a',encoding='utf-8') as f:f.write(line+'\n')
        print(line,flush=True)
        write_json(ctx['root']/f'progress_p{seed}.json',dict(policy_seed=seed,
            completed=sum(1 for t in rows if (ctx['root']/'episodes'/f'{t["task_id"]}.json').exists()),total=len(rows),current=task['task_id']))
    return dict(policy_seed=seed,new_episodes=len(times),evaluation_seconds=sum(times))


def run_pool(ctx,baseline_only=False):
    started=time.perf_counter();worker_results=[]
    with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context('spawn')) as executor:
        pending={executor.submit(run_policy,(ctx,s,baseline_only)) for s in ctx['config']['policy_seeds']}
        while pending:
            done,pending=wait(pending,timeout=15,return_when=FIRST_COMPLETED)
            for f in done:
                r=f.result();worker_results.append(r);print('worker completed '+str(r),flush=True)
            count=len(list((ctx['root']/'episodes').glob('*.json')))
            progress(ctx,'pilot' if baseline_only else 'running',count,elapsed_seconds=time.perf_counter()-started)
    return worker_results


def pilot(ctx):
    prepare(ctx);started=time.perf_counter();runs=run_pool(ctx,True)
    checked=0
    for t in tasks(ctx):
        if t['point_id'] not in ['reference_60_x1','joint_60_x1'] or t['evaluation_seed'] not in ctx['config']['development_seeds']:continue
        r=read(ctx,ctx['root']/'episodes'/f'{t["task_id"]}.json')
        if r.get('reference_replayed_numeric_fields',0)<80:raise AssertionError('parallel retained-policy replay incomplete')
        checked+=1
    if checked!=18:raise AssertionError('18 retained-policy checks required')
    check(ctx)
    return write(ctx,ctx['root']/'pilot.json',dict(passed=True,replayed_episodes=18,workers=3,
        worker_results=runs,wall_seconds=time.perf_counter()-started,new_training_tasks=0))


def evaluate(ctx):
    prepare(ctx)
    if not read(ctx,ctx['root']/'pilot.json')['passed']:raise ValueError('parallel baseline reproduction required')
    progress(ctx,'running');started=time.perf_counter();run_pool(ctx)
    check(ctx);result=report(ctx);verification=verify(ctx)
    progress(ctx,'evaluated',len(tasks(ctx)),elapsed_seconds=time.perf_counter()-started)
    return verification


def frame(ctx):
    rows=[]
    for t in tasks(ctx):
        r=read(ctx,ctx['root']/'episodes'/f'{t["task_id"]}.json')
        if r['task']!=t or not r['evaluation_parameters_frozen']:raise ValueError('episode mismatch')
        rows.append({**t,**{k:v for k,v in r.items() if isinstance(v,(float,int)) or v is None}})
    return pd.DataFrame(rows)


def report(ctx):
    df=frame(ctx);folder=ctx['root']/'tables';folder.mkdir(exist_ok=True)
    df.to_csv(folder/'episode_metrics.csv',index=False)
    metrics=['goodput_mbps','plr','pu_access_rate','pu_active_interference_rate','underlay_active_interference_rate',
        'underlay_transmissions','underlay_goodput_mbps','overlay_goodput_mbps','ol_interference_count','ul_interference_count',
        'busy_channel_slots','ul_active_channel_slots']
    df.groupby('point_id')[metrics].agg(lambda x:x.mean(skipna=False)).to_csv(folder/'condition_summary.csv')
    rng=np.random.default_rng(ctx['config']['bootstrap_seed']);draws=rng.integers(0,3,(ctx['config']['bootstrap_draws'],3))
    stats=[]
    for point in ctx['config']['points']:
        d=df[df.point_id==point['point_id']]
        matrix=lambda m:d.pivot(index='policy_seed',columns='evaluation_seed',values=m).reindex(index=[1,3,5],columns=ctx['seeds']).to_numpy()
        for metric in ['goodput_mbps','plr','pu_active_interference_rate','underlay_transmissions']:
            stats.append(dict(point_id=point['point_id'],metric=metric,estimand='episode macro mean',**summarize(matrix(metric),draws)))
        stats.append(dict(point_id=point['point_id'],metric='pooled_ul_active_risk',estimand='pooled UL busy exposure ratio',
            **summarize(matrix('underlay_active_interference_rate'),draws,matrix('ul_interference_count'),matrix('ul_active_channel_slots'))))
        busy=d.busy_channel_slots.to_numpy()
        ul=float(np.mean(d.ul_interference_count.to_numpy()/busy));ol=float(np.mean(d.ol_interference_count.to_numpy()/busy))
        if not np.isclose(ul+ol,d.pu_active_interference_rate.mean(),atol=1e-12):raise AssertionError('mode contribution denominator mismatch')
        for metric,value in [('ul_contribution_active',ul),('ol_contribution_active',ol)]:
            stats.append(dict(point_id=point['point_id'],metric=metric,estimand='episode macro contribution with PU-busy denominator',mean=value,low=None,high=None))
    pd.DataFrame(stats).to_csv(folder/'plot_statistics.csv',index=False)
    return write(ctx,ctx['root']/'analysis_manifest.json',dict(passed=True,episodes=len(df),
        outputs={str(p):file_hash(p) for p in sorted(folder.glob('*.csv'))},new_training_tasks=0,
        visual_qa_completed=False,conditional_risk_estimand='pooled counts; zero total UL exposure is NA',
        interval_scope='training-seed bootstrap, fixed common trace pool; only 3 independent training seeds'))


def verify(ctx):
    frozen=read(ctx,ctx['root']/'protocol_frozen.json');original.verify_files(frozen['prepared_files'])
    analysis=read(ctx,ctx['root']/'analysis_manifest.json');original.verify_files(analysis['outputs']);df=frame(ctx)
    if len(df)!=len(tasks(ctx)) or not df.evaluation_parameters_frozen.all():raise AssertionError('incomplete pool')
    if (df.packet_bit_ledger_max_abs_residual>1e-4).any():raise AssertionError('bit ledger')
    zero=df.ul_active_channel_slots==0
    if df.loc[zero,'underlay_active_interference_rate'].notna().any():raise AssertionError('no exposure imputed as zero')
    check(ctx)
    return write(ctx,ctx['root']/'verification.json',dict(passed=True,episodes=len(df),new_training_tasks=0,
        policies=3,evaluation_traces=len(ctx['seeds']),protected_files_unchanged=len(ctx['protected']),visual_qa_completed=False))
