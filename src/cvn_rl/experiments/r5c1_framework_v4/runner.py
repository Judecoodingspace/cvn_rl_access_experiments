"""Two fresh 20k training streams; full checkpoints, immutable baseline reuse."""
import gc
import os
import time
import traceback
from pathlib import Path
from ..r5c1_framework_v1.protocol import ROOT,read,sha,runtime,tree_hash
from ..r5c1_framework_v1.runner import writer
from ..r5c1_framework_v1.checkpoint import load
from ..r5c1_framework_v1.cost import check_resources
from ..r5c1_framework_v1.sources import verify_manifest
from ..r5c1_framework_v3.runner import initialize_tracking,training_step,snapshot,commit,defer_interrupts
from ..r5c1_framework_v3_continue.runner import copy_verified
from .protocol import SPEC,RUN_ROOT,PROOF,ROWS,PARENT,specification,sources,baseline_inputs,write,verify
from .engine import build,evaluate,frozen_weights,state_hash
from .reporting import render


def inherit_baselines(root):
    for row in ['A1','B1']:
        source=PARENT/'tasks'/row;dest=Path(root)/'tasks'/row
        copy_verified(source/'training_snapshot.json',dest/'training_snapshot.json')
        for p in (source/'validation').glob('s*/*.json'):
            copy_verified(p,dest/p.relative_to(source))
    write(Path(root)/'baseline_reuse.json',{'newly_trained':False,'inputs':baseline_inputs(),
          'rows':['A1','B1'],'controlled_points':[0,5000,10000,15000,20000],
          'scope':'native algorithms, physical task, common cap and validation protocol unchanged'})


def ensure_validation(engine,folder,spec):
    seed=spec['evaluation']['seed'];p=Path(folder)/'validation'/f's{engine.controlled}'/f'{seed}.json'
    identity=engine.policy_hash()
    if p.exists():
        old=read(p)
        if old['parent_hash']!=identity or old['spec_sha256']!=sha(SPEC):raise ValueError('validation identity conflict')
        return
    start=time.perf_counter();r=evaluate(engine,seed,spec['evaluation']['score_slots'])
    r.update(parent_hash=identity,spec_sha256=sha(SPEC),kind='validation',method='r5c1_mask_power_v4',
             training_repeats=1,research_evidence=False,wall_seconds=time.perf_counter()-start)
    write(p,r)


def retain_milestone(folder,point):
    active=Path(folder)/'active';meta=read(active/'commit.json')
    dest=Path(folder)/'milestones'/f's{point}'
    if (dest/'commit.json').exists():
        old,old_meta=load(dest);current,_=load(active)
        if old_meta['sources']!=meta['sources'] or old.controlled!=point or state_hash(old)!=state_hash(current):
            raise ValueError('existing milestone belongs to a different scientific restart state')
        return
    for name in [meta['payload'],meta['ledger'],'commit.json']:copy_verified(active/name,dest/name)
    copy=read(dest/'commit.json')
    if copy!=meta or read(dest/copy['ledger'])['controlled']!=point:raise AssertionError('milestone differs')


def publish(root,engine,phase,completed,started):
    counts={r:(read(Path(root)/'tasks'/r/'training_snapshot.json')['controlled'] if (Path(root)/'tasks'/r/'training_snapshot.json').exists() else 0) for r in ROWS}
    if engine is not None:counts[engine.row]=engine.controlled
    p={'schema':'r5c1_v4_progress','phase':phase,'pid':os.getpid(),'time_local':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
       'row':engine.row if engine is not None else None,'row_controlled':counts,'target_per_row':20000,
       'completed_rows':list(completed),'elapsed_seconds_this_session':time.perf_counter()-started,
       'resources':check_resources(root),'training_repeats':1,'baseline_rows_reused':['A1','B1'],
       'automatic_continuation':False}
    write(Path(root)/'progress.json',p)
    print(f"{p['time_local']} {phase} | "+' | '.join(f'{r} {n}/20000' for r,n in counts.items()),flush=True)


def run():
    runtime();s=specification();binding=sources();baseline=baseline_inputs();ready=verify()
    if not ready['ready']:raise ValueError('matching v4 preflight required; inspect verify/preflight result')
    proof=read(PROOF);verify_manifest(proof['evidence'])
    root=RUN_ROOT;engine=None;folder=None;completed=[];safe=True;started=time.perf_counter()
    with writer(root),defer_interrupts() as stop:
        manifest=root/'run_manifest.json'
        if manifest.exists():
            old=read(manifest)
            if old['sources']!=binding or old['baseline_inputs']!=baseline:raise ValueError('resume source/input drift')
        else:
            write(manifest,{'schema':'r5c1_v4_manual_20k','sources':binding,'baseline_inputs':baseline,
                'spec_sha256':sha(SPEC),'preflight_sha256':sha(PROOF),'target':20000,'rows':ROWS,
                'training_repeats':1,'old_RL_weights_or_replay_used':False,'technical_weights_used':False,
                'automatic_beyond_20k':False,'new_expected_physical_slots':71600,
                'created_local':time.strftime('%Y-%m-%dT%H:%M:%S%z')})
        inherit_baselines(root)
        if (root/'complete_20k.json').exists():
            receipt=read(root/'complete_20k.json');verify_manifest(receipt['sources'])
            for row in ROWS:verify_manifest(read(root/'tasks'/row/'complete.json')['outputs'])
            print('Both v4 streams already complete; no training repeated.',flush=True);return
        try:
            for row in ROWS:
                folder=root/'tasks'/row
                if (folder/'complete.json').exists():
                    r=read(folder/'complete.json')
                    if r['sources']!=binding:raise ValueError('completed row source drift')
                    verify_manifest(r['outputs']);completed.append(row);continue
                if (folder/'active/commit.json').exists():
                    engine,meta=load(folder/'active')
                    if (meta['sources']!=binding or engine.row!=row or engine.agents.root!=s['policy_root'] or
                        engine.recipe!=s['recipe'] or engine.controls!=s['controls']):raise ValueError('resume identity mismatch')
                else:
                    engine=build(row,s['policy_root'],s);initialize_tracking(engine)
                    expected=read(PARENT/'tasks'/row/'training_snapshot.json')['initial_weights']
                    if frozen_weights(engine)!=expected:raise ValueError('fresh initialization differs from registered v3 initialization')
                    engine.start(s['train_seeds'][0],split='v4_train')
                    commit(engine,folder,binding,root,'fresh_initialization')
                if engine.controlled==0:
                    publish(root,engine,'validation',completed,started)
                    ensure_validation(engine,folder,s);retain_milestone(folder,0);render(root)
                publish(root,engine,'training',completed,started)
                while True:
                    if stop['requested']:raise KeyboardInterrupt('graceful stop')
                    if engine.t==engine.slots:
                        if not any(e['seed']==engine.physical_seed for e in engine.preview['episodes']):
                            engine.preview['episodes'].append({'seed':engine.physical_seed,'controlled_end':engine.controlled,
                                'physical_hash':engine.physical_hash,'control_cap_hash':engine.control_cap_hash,'counters':engine.total.export()})
                        latest=read(folder/'active/commit.json');ledger=read(folder/'active'/latest['ledger'])
                        if ledger['controlled']!=engine.controlled or ledger['t']!=engine.t:
                            commit(engine,folder,binding,root,'episode_boundary')
                        snapshot(engine,folder);publish(root,engine,'validation',completed,started)
                        ensure_validation(engine,folder,s);retain_milestone(folder,engine.controlled);render(root)
                        if engine.controlled==20000:break
                        if engine.controlled>20000:raise AssertionError('20k budget exceeded')
                        engine.start(s['train_seeds'][engine.controlled//5000],split='v4_train')
                        publish(root,engine,'training',completed,started)
                    safe=False;training_step(engine);safe=True
                    if engine.t<engine.slots and engine.controlled and engine.controlled%1000==0 and engine.t>engine.passive:
                        commit(engine,folder,binding,root,'periodic_1000')
                    if engine.controlled and engine.controlled%500==0 and engine.t>engine.passive:
                        snapshot(engine,folder);publish(root,engine,'training',completed,started)
                snapshot(engine,folder)
                required=[folder/'training_snapshot.json',folder/'active/commit.json']
                meta=read(folder/'active/commit.json');required += [folder/'active'/meta['payload'],folder/'active'/meta['ledger']]
                for milestone in (folder/'milestones').iterdir():
                    m=read(milestone/'commit.json');required += [milestone/'commit.json',milestone/m['payload'],milestone/m['ledger']]
                required += list((folder/'validation').glob('s*/*.json'))
                write(folder/'complete.json',{'row':row,'controlled':20000,'sources':binding,
                    'outputs':{p.relative_to(ROOT).as_posix():sha(p) for p in required}})
                completed.append(row);publish(root,engine,'row_complete',completed,started)
                engine=None;gc.collect()
            plot=render(root);assert plot['validation_records']==20 and plot['new_validation_records']==10
            records=[read(p) for p in (root/'tasks').glob('*/validation/s*/*.json')]
            for k in [0,5000,10000,15000,20000]:
                chosen=[r for r in records if r['checkpoint']==k]
                assert len(chosen)==4 and len({r['physical_hash'] for r in chosen})==1
                assert len({r['control_cap_hash'] for r in chosen if r['row'].startswith('B')})==1
            for row in ROWS:
                p=read(root/'tasks'/row/'training_snapshot.json')
                assert p['controlled']==20000 and p['training_physical_slots']==20800 and len(p['episodes'])==4
            verify_manifest(binding);verify_manifest(baseline)
            write(root/'complete_20k.json',{'passed':True,'sources':binding,'rows_trained':ROWS,'target_per_row':20000,
                'training_repeats':1,'new_training_physical_slots':41600,'new_validation_physical_slots':30000,
                'new_physical_slots_total':71600,'reused_baseline_validation_records':10,
                'endpoint_tests_opened':False,'convergence_or_superiority_claim':False,'automatic_continuation':False,
                'wall_seconds_last_session':time.perf_counter()-started})
            publish(root,None,'complete_20k_stop',completed,started)
        except BaseException as exc:
            if engine is not None and folder is not None and safe:
                commit(engine,folder,binding,root,'graceful_stop' if isinstance(exc,KeyboardInterrupt) else 'error_safe_boundary')
                snapshot(engine,folder)
                publish(root,engine,'interrupted_resume_same_command' if isinstance(exc,KeyboardInterrupt) else 'error',completed,started)
            elif engine is not None:publish(root,engine,'error_last_safe_checkpoint_preserved',completed,started)
            write(root/'last_error.json',{'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()})
            raise
