"""Isolated supplementary sensitivity; frozen parent evaluators stay unmodified."""
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from copy import deepcopy
import multiprocessing as mp
from pathlib import Path
import time
import pandas as pd
from cvn_rl.experiments.vt_pu_current_figures_v1 import engine as parent
from cvn_rl.experiments.vt_pu_reference120_extension_v1 import engine as reference
from cvn_rl.experiments.vt_pu_reference120_extension_v1.core import compare_replay
from cvn_rl.experiments.vt_pu_robustness_v1.scenarios import world_entry
from cvn_rl.simulation.revision_physics_spec import file_hash,digest
from .core import POINTS,perturb

ROOT=parent.ROOT
CONTRACT=parent.DOC/'design/gain_position120_extension_contract_20261017.md'


def context():
    previous=reference.context()
    frozen=parent.read(previous,previous['root']/'protocol_frozen.json')
    analysis=parent.read(previous,previous['root']/'analysis_manifest.json')
    verified=parent.read(previous,previous['root']/'verification.json')
    if not verified['passed'] or verified['episodes']!=225:raise ValueError('Reference120 must be complete')
    protected={**previous['protected'],**previous['sources'],**frozen['prepared_files'],**analysis['outputs']}
    for name in ['protocol_frozen.json','analysis_manifest.json','verification.json','pilot.json']:
        p=previous['root']/name;protected[str(p)]=file_hash(p)
    for p in sorted((previous['root']/'episodes').glob('*.json')):protected[str(p)]=file_hash(p)
    sources={str(p):file_hash(p) for p in [CONTRACT,ROOT/'scripts/vt_pu_gain_position120_v1.py',
        ROOT/'tests/test_vt_pu_gain_position120_v1.py',*sorted(Path(__file__).parent.glob('*.py'))]}
    config=deepcopy(previous['config'])
    config.update(version='vt_pu_gain_position120_v1',points=deepcopy(POINTS),
        output_root='results/revision_round2/r2_r02c01_r05c03_vt_pu_gain_position120_v1')
    ctx={**previous,'reference120':previous,'config':config,'sources':sources,'protected':protected,
        'root':ROOT/config['output_root']/'full25'}
    ctx['signature']=digest(dict(config=config,sources=sources,protected=protected,
        reference120_signature=previous['signature'],purpose='120-km/h observation sensitivity; no training'))
    parent.check(ctx)
    return ctx


def prepare(ctx):
    marker=ctx['root']/'protocol_frozen.json'
    if marker.exists():
        r=parent.read(ctx,marker);parent.original.verify_files(r['prepared_files']);return r
    if not parent.read(ctx,ctx['root']/'validation.json')['passed']:raise ValueError('Validation required')
    previous=ctx['reference120'];identities=parent.read(previous,previous['root']/'retained_policies.json')
    parent.write(ctx,ctx['root']/'retained_policies.json',dict(policies=identities['policies'],
        calibration_parameter_hash=ctx['parameters']['parameter_hash']))
    pd.DataFrame(parent.tasks(ctx)).to_csv(ctx['root']/'tasks.csv',index=False)
    prepared={str(ctx['root']/n):file_hash(ctx['root']/n) for n in ['validation.json','retained_policies.json','tasks.csv']}
    assert len(parent.tasks(ctx))==450
    parent.check(ctx)
    return parent.write(ctx,marker,dict(episodes=450,new_training_tasks=0,policies=3,evaluation_traces=25,
        points=POINTS,config=ctx['config'],sources=ctx['sources'],protected_files=ctx['protected'],prepared_files=prepared,
        reference120_signature=previous['signature'],observation_rule='Deterministic observation_variant on immutable high120_reference, uniform per-coordinate position noise; no truth or guidance changes',
        statistical_scope='Same previously used 25-trace pool; no independent confirmation'))


def case(ctx,point,seed):
    source=next(c for c in ctx['base']['config']['conditions'] if c['condition_id']=='high120_reference')
    if source['speed_kmh']!=120 or source['changes']!={}:raise AssertionError('Reference120 source mismatch')
    b=parent.load_view(ctx['base'],source,seed)
    entry=world_entry(ctx['base']['formal']['entry'],source)
    b=perturb(b,entry,point.get('observation_changes',{}))
    tr=parent.configure_trace(ctx['base'],b,120,seed)
    tr=parent.replace_theta(tr,parent.causal_markov_theta(tr.occupancy,.2,.2,1,start_slot=50),{'source':'P2_frozen_rule'})
    cb,margins=parent.protected_bundle(b,ctx['parameters'],1)
    return cb,parent.trace_with_cap(tr,cb),margins


def worker(args):
    ctx,seed,pilot_only=args
    agent=parent.upstream.load_reference(ctx['parent'],seed,False)
    if pilot_only:
        zero=dict(point_id='reference_120_x1',observation_changes={})
        b,tr,margins=case(ctx,zero,860101)
        result=parent.service.evaluate_episode(ctx,agent,b,tr,margins,'service_3200b')
        previous=ctx['reference120'];path=previous['root']/'episodes'/f'reference_120_x1_e860101_p{seed}.json'
        old=parent.read(previous,path);matched=compare_replay(old,result)
        assert matched>=80
        parent.write(ctx,ctx['root']/'pilot'/f'replay_p{seed}.json',dict(passed=True,matched_numeric_fields=matched,
            policy_seed=seed,parent_episode_hash=file_hash(path),**result))
    rows=[t for t in parent.tasks(ctx) if t['policy_seed']==seed]
    if pilot_only:rows=[t for t in rows if t['evaluation_seed']==860101 and
        t['point_id'] in ['gain_bias_minus6_db_120','position_sigma_20_m_120']]
    durations=[]
    for task in rows:
        path=ctx['root']/'episodes'/f'{task["task_id"]}.json'
        if path.exists():
            r=parent.read(ctx,path)
            if r['task']!=task or not r['evaluation_parameters_frozen']:raise ValueError('Resume identity mismatch')
            continue
        point=next(p for p in POINTS if p['point_id']==task['point_id'])
        b,tr,margins=case(ctx,point,task['evaluation_seed'])
        result=parent.service.evaluate_episode(ctx,agent,b,tr,margins,'service_3200b')
        parent.write(ctx,path,dict(**result,task=task,source_condition=point['source_condition'],
            observation_changes=point['observation_changes'],effective_margin_min=float(margins.min()),
            effective_margin_max=float(margins.max()),independent_confirmation=False))
        durations.append(result['wall_seconds'])
        line=f'p{seed} {task["task_id"]} {result["wall_seconds"]:.2f}s'
        with (ctx['root']/f'worker_p{seed}.log').open('a',encoding='utf-8') as f:f.write(line+'\n')
        print(line,flush=True)
    return dict(policy_seed=seed,new_episodes=len(durations),evaluation_seconds=sum(durations))


def pool(ctx,pilot_only=False):
    started=time.perf_counter();results=[]
    with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context('spawn')) as ex:
        pending={ex.submit(worker,(ctx,s,pilot_only)) for s in ctx['config']['policy_seeds']}
        while pending:
            done,pending=wait(pending,timeout=15,return_when=FIRST_COMPLETED)
            for future in done:results.append(future.result())
            count=len(list((ctx['root']/'episodes').glob('*.json')))
            parent.progress(ctx,'pilot' if pilot_only else 'running',count,elapsed_seconds=time.perf_counter()-started)
    return results


def pilot(ctx):
    prepare(ctx);marker=ctx['root']/'pilot.json'
    if marker.exists():return parent.read(ctx,marker)
    results=pool(ctx,True)
    for seed in ctx['config']['policy_seeds']:
        assert parent.read(ctx,ctx['root']/'pilot'/f'replay_p{seed}.json')['matched_numeric_fields']>=80
    parent.check(ctx)
    return parent.write(ctx,marker,dict(passed=True,replayed_reference120_episodes=3,
        new_pilot_episodes=6,pilot_episodes_included_in_450=True,worker_results=results,new_training_tasks=0))


def evaluate(ctx):
    prepare(ctx)
    if not parent.read(ctx,ctx['root']/'pilot.json')['passed']:raise ValueError('Pilot required')
    pool(ctx);parent.check(ctx);parent.report(ctx);result=parent.verify(ctx)
    parent.progress(ctx,'evaluated',450)
    return result
