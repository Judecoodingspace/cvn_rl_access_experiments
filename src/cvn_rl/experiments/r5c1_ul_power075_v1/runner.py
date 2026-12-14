import gc
import os
import time
import traceback
from pathlib import Path
from ..r5c1_framework_v1.protocol import runtime,sha
from ..r5c1_framework_v1.runner import writer
from ..r5c1_framework_v1.checkpoint import load
from ..r5c1_framework_v1.sources import verify_manifest
from ..r5c1_framework_v3.runner import initialize_tracking,training_step,snapshot,commit,defer_interrupts
from ..r5c1_framework_v3_continue.runner import copy_verified
from .protocol import ROOT,RUN,SPEC,PROOF,read,write,sources,specification,verify
from .engine import build,evaluate,state_hash
from .reporting import render


def validation(engine,folder,spec):
    path=folder/'validation'/f's{engine.controlled}'/f'{spec["evaluation"]["seed"]}.json'
    identity=engine.policy_hash()
    if path.exists():
        r=read(path)
        if r['parent_hash']!=identity or r['spec_sha256']!=sha(SPEC):raise ValueError('validation identity conflict')
        return
    begin=time.perf_counter();r=evaluate(engine,spec['evaluation']['seed'],spec['evaluation']['score_slots'])
    r.update(parent_hash=identity,spec_sha256=sha(SPEC),kind='development_validation',
             wall_seconds=time.perf_counter()-begin,training_repeats=1,final_test=False)
    write(path,r)


def milestone(folder,point):
    active=folder/'active';m=read(active/'commit.json');dest=folder/'milestones'/f's{point}'
    if (dest/'commit.json').exists():
        retained,_=load(dest);current,_=load(active)
        if state_hash(retained)!=state_hash(current):raise ValueError('milestone is immutable')
        return
    for name in [m['payload'],m['ledger'],'commit.json']:copy_verified(active/name,dest/name)


def progress(engine,phase,started):
    r=dict(phase=phase,pid=os.getpid(),controlled=engine.controlled if engine else 0,target=20000,
        elapsed_seconds=time.perf_counter()-started,time_local=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        training_repeats=1,automatic_extension=False)
    write(RUN/'progress.json',r)
    print(f'{r["time_local"]} {phase}: B2 {r["controlled"]}/20000',flush=True)


def run(until=20000):
    runtime();spec=specification()
    if until not in spec['evaluation']['points'][1:]:raise ValueError('use a registered validation stop point')
    if not verify()['ready']:raise ValueError('current-source preflight required')
    binding=sources();verify_manifest(read(PROOF)['evidence'])
    started=time.perf_counter();engine=None;safe=True
    with writer(RUN),defer_interrupts() as stop:
        folder=RUN/'tasks/B2';manifest=RUN/'run_manifest.json'
        if manifest.exists():
            if read(manifest)['sources']!=binding:raise ValueError('resume source drift')
        else:write(manifest,dict(sources=binding,spec_sha256=sha(SPEC),preflight_sha256=sha(PROOF),
            fresh_initialization=True,rows=['B2'],training_repeats=1,target=20000,automatic_extension=False))
        if (RUN/'complete_20k.json').exists():
            verify_manifest(read(RUN/'complete_20k.json')['outputs']);print('Already complete; no training repeated.');return
        try:
            if (folder/'active/commit.json').exists():
                engine,m=load(folder/'active')
                if m['sources']!=binding or engine.row!='B2' or engine.agents.root!=spec['policy_root']:raise ValueError('resume identity')
            else:
                engine=build('B2',spec['policy_root']);initialize_tracking(engine)
                engine.start(spec['train_seeds'][0],split='ul_power075_train')
                commit(engine,folder,binding,RUN,'fresh_initialization')
            # A checkpoint at a validation point precedes its evaluation, so a
            # stopped process can publish the missing validation without training.
            if engine.controlled in spec['evaluation']['points']:
                validation(engine,folder,spec);milestone(folder,engine.controlled);render(RUN)
            progress(engine,'training',started)
            while engine.controlled<until:
                if stop['requested']:raise KeyboardInterrupt('graceful stop')
                if engine.t==engine.slots:
                    engine.start(spec['train_seeds'][engine.controlled//5000],split='ul_power075_train')
                safe=False;training_step(engine);safe=True
                if engine.t==engine.slots:
                    engine.preview['episodes'].append(dict(seed=engine.physical_seed,controlled_end=engine.controlled,
                        physical_hash=engine.physical_hash,counters=engine.total.export()))
                if engine.t>engine.passive and engine.controlled%250==0:progress(engine,'training',started)
                if engine.t>engine.passive and (engine.controlled%1000==0 or engine.controlled in spec['evaluation']['points']):
                    commit(engine,folder,binding,RUN,'periodic_or_validation_boundary');snapshot(engine,folder)
                if engine.controlled in spec['evaluation']['points'] and engine.t>engine.passive:
                    progress(engine,'validation',started);validation(engine,folder,spec);milestone(folder,engine.controlled);render(RUN)
            snapshot(engine,folder);result=render(RUN)
            if until==20000:
                assert engine.preview['physical_slots']==20800
                assert engine.agents.members[0].updates==4751 and len(engine.agents.members[0].core.replay)==100000
                verify_manifest(binding)
                assert verify()['ready']
                kept=[folder/'training_snapshot.json',folder/'active/commit.json']
                m=read(folder/'active/commit.json');kept += [folder/'active'/m['payload'],folder/'active'/m['ledger']]
                kept+=list((folder/'validation').glob('s*/*.json'))+list((RUN/'reports').glob('*'))
                for d in (folder/'milestones').iterdir():
                    m=read(d/'commit.json');kept += [d/'commit.json',d/m['payload'],d/m['ledger']]
                write(RUN/'complete_20k.json',dict(passed=True,sources=binding,outputs={p.relative_to(ROOT).as_posix():sha(p) for p in kept},
                    target=20000,training_repeats=1,training_physical_slots=20800,validation_physical_slots=21000,
                    final_test_opened=False,automatic_extension=False,report=result))
            progress(engine,'complete_20k' if until==20000 else 'registered_pause',started)
            return result
        except BaseException as exc:
            if engine is not None and safe:
                commit(engine,folder,binding,RUN,'interrupted' if isinstance(exc,KeyboardInterrupt) else 'error');snapshot(engine,folder)
                progress(engine,'interrupted_resume_same_command' if isinstance(exc,KeyboardInterrupt) else 'error',started)
            write(RUN/'last_error.json',dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc(),safe_checkpoint_preserved=True))
            raise
