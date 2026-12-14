"""One fresh OL stream, a mandatory 5k stop, then gated manual continuation."""
import os
import time
import traceback
from pathlib import Path
from ..r5c1_framework_v1.protocol import ROOT,read,sha,runtime
from ..r5c1_framework_v1.sources import verify_manifest
from ..r5c1_framework_v1.runner import writer
from ..r5c1_framework_v1.checkpoint import load
from ..r5c1_framework_v1.cost import check_resources
from ..r5c1_framework_v3.runner import initialize_tracking,training_step,snapshot as old_snapshot,commit,defer_interrupts
from ..r5c1_framework_v3_continue.runner import copy_verified
from ..r5c1_framework_v4.runner import retain_milestone
from .protocol import SPEC,RUN_ROOT,PROOF,PARENT,specification,sources,reference_inputs,verify,write
from .engine import build,evaluate,frozen_weights
from .reporting import render


def snapshot(engine,folder):
    old_snapshot(engine,folder)
    p=Path(folder)/'training_snapshot.json';d=read(p);a=engine.agents.members[0]
    d.update(method='OL_ESN_DDQN_v5',backbone=engine.backbone,complete_model_hash=frozen_weights(engine),
        input_raw=77,input_encoded=a.core.train_dim,encoder_calls_this_episode=a.encoder_calls,
        encoder_last_slot=a.encoder_last_slot.tolist(),fixed_reservoir_not_trainable=True)
    write(p,d)


def inherit_references(root):
    for row,dest in [('A1','A1'),('A2','A2_v4')]:
        for k in [0,5000,10000,15000,20000]:
            src=PARENT/'tasks'/row/'validation'/f's{k}'/'66224001.json'
            copy_verified(src,Path(root)/'references'/dest/'validation'/f's{k}'/'66224001.json')
    write(Path(root)/'reference_reuse.json',{'inputs':reference_inputs(),'trained_again':False,
        'scope':'same physical task, OL mask, power, MAC, reward, prediction and validation protocol'})


def ensure_validation(engine,folder,evaluation):
    seed=evaluation['seed'];p=Path(folder)/'validation'/f's{engine.controlled}'/f'{seed}.json'
    identity=engine.policy_hash()
    if p.exists():
        r=read(p)
        if r['parent_hash']!=identity or r['spec_sha256']!=sha(SPEC):raise ValueError('validation identity conflict')
        return r
    started=time.perf_counter();r=evaluate(engine,seed,evaluation['score_slots'])
    r.update(parent_hash=identity,spec_sha256=sha(SPEC),method='OL_ESN_DDQN_v5',kind='validation',
        training_repeats=1,research_evidence=False,wall_seconds=time.perf_counter()-started)
    write(p,r);return r


def gate(root,binding):
    s=specification();root=Path(root);seed=str(s['evaluation']['seed'])+'.json'
    p=root/'tasks/A2/validation/s5000'/seed
    old=root/'references/A2_v4/validation/s5000'/seed;base=root/'references/A1/validation/s5000'/seed
    if not p.exists():raise ValueError('5k validation is required before a gate decision')
    n,o,b=[read(x) for x in [p,old,base]]
    assert len({x['physical_hash'] for x in [n,o,b]})==1
    a,c,d=n['score'],o['score'],b['score']
    checks={'G_at_least_5pct_above_v4':a['goodput_mbps_per_VT']>=1.05*c['goodput_mbps_per_VT'],
        'PLR_not_higher_than_v4':a['overflow_PLR']<=c['overflow_PLR'],
        'CL_per_attempt_lower_than_v4':a['CL_per_attempt']<c['CL_per_attempt'],
        'PU_active_risk_lower_than_Induced':a['PU_active_risk']<d['PU_active_risk']}
    result={'passed':all(checks.values()),'checks':checks,'sources':binding,
        'inputs':{x.relative_to(ROOT).as_posix():sha(x) for x in [p,old,base]},
        'kind':'prespecified_single_validation_development_screen_not_convergence_or_test',
        'new':{k:a[k] for k in ['goodput_mbps_per_VT','overflow_PLR','PU_active_risk','CL_per_attempt']},
        'v4':{k:c[k] for k in ['goodput_mbps_per_VT','overflow_PLR','PU_active_risk','CL_per_attempt']},
        'induced':{k:d[k] for k in ['goodput_mbps_per_VT','overflow_PLR','PU_active_risk','CL_per_attempt']}}
    write(root/'gate_5k.json',result);return result


def publish(root,engine,phase,started):
    p={'phase':phase,'pid':os.getpid(),'controlled':engine.controlled,'target_max':20000,
        'row':'A2_ESN','time_local':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        'elapsed_seconds_this_session':time.perf_counter()-started,'resources':check_resources(root),
        'automatic_continuation':False,'UL_changed':False}
    write(Path(root)/'progress.json',p)
    print(f"{p['time_local']} {phase}: A2_ESN {engine.controlled:,}/20,000",flush=True)


def run(until=5000):
    if until not in [5000,20000]:raise ValueError('only 5k or gated 20k endpoints supported')
    runtime();s=specification();binding=sources();refs=reference_inputs()
    if not verify()['ready']:raise ValueError('matching ESN preflight required')
    root=RUN_ROOT;folder=root/'tasks/A2';started=time.perf_counter();engine=None;safe=True
    with writer(root),defer_interrupts() as stop:
        m=root/'run_manifest.json'
        if m.exists():
            old=read(m)
            if old['sources']!=binding or old['references']!=refs:raise ValueError('resume source/input drift')
        else:
            if until!=5000:raise ValueError('first invocation must stop at 5k')
            write(m,{'schema':'r5c1_OL_ESN_v5','sources':binding,'references':refs,'spec_sha256':sha(SPEC),
                'preflight_sha256':sha(PROOF),'training_repeats':1,'initial_or_technical_weights_reused':False,
                'created_local':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'automatic_continuation':False})
        inherit_references(root)
        if until==20000:
            g=gate(root,binding)
            if not g['passed']:raise ValueError('prespecified 5k gate failed; no further training authorized by this protocol')
        try:
            if (folder/'active/commit.json').exists():
                engine,meta=load(folder/'active')
                if meta['sources']!=binding or engine.backbone!=s['backbone'] or engine.agents.root!=s['policy_root']:
                    raise ValueError('checkpoint/source identity conflict')
            else:
                engine=build(s['policy_root'],s);initialize_tracking(engine)
                engine.start(s['train_seeds'][0],split='v5_train')
                commit(engine,folder,binding,root,'fresh_ESN_initialization')
            if engine.controlled>=until:
                done=root/f'complete_{until}.json'
                if done.exists():verify_manifest(read(done)['outputs'])
                snapshot(engine,folder);render(root)
                print(f'Already at {engine.controlled}; no repeated training.',flush=True)
                return read(root/'gate_5k.json') if engine.controlled==5000 else {'controlled':engine.controlled}
            if engine.controlled==0:
                publish(root,engine,'validation',started);ensure_validation(engine,folder,s['evaluation'])
                retain_milestone(folder,0);render(root)
            publish(root,engine,'training',started)
            while True:
                if stop['requested']:raise KeyboardInterrupt('graceful stop')
                if engine.t==engine.slots:
                    if not any(e['seed']==engine.physical_seed for e in engine.preview['episodes']):
                        engine.preview['episodes'].append({'seed':engine.physical_seed,'controlled_end':engine.controlled,
                            'physical_hash':engine.physical_hash,'control_cap_hash':engine.control_cap_hash,'counters':engine.total.export()})
                    snapshot(engine,folder);commit(engine,folder,binding,root,'episode_boundary')
                    publish(root,engine,'validation',started);ensure_validation(engine,folder,s['evaluation'])
                    retain_milestone(folder,engine.controlled);render(root)
                    copy_verified(folder/'training_snapshot.json',folder/'milestones'/f's{engine.controlled}'/'training_snapshot.json')
                    if engine.controlled==5000:gate(root,binding)
                    if engine.controlled==until:break
                    engine.start(s['train_seeds'][engine.controlled//5000],split='v5_train')
                    publish(root,engine,'training',started)
                safe=False;training_step(engine);safe=True
                if engine.controlled and engine.t>engine.passive:
                    if engine.controlled%1000==0 and engine.t<engine.slots:commit(engine,folder,binding,root,'periodic_1000')
                    if engine.controlled%500==0:snapshot(engine,folder);publish(root,engine,'training',started)
            expected_updates=(until-1000)//4+1
            assert engine.agents.members[0].updates==expected_updates
            assert engine.preview['physical_slots']==until+(until//5000)*200
            verify_manifest(binding);verify_manifest(refs);snapshot(engine,folder)
            required=list((folder/'validation').glob('s*/*.json'))
            for cp in sorted((folder/'milestones').iterdir()):
                meta=read(cp/'commit.json');required += [cp/'commit.json',cp/meta['payload'],cp/meta['ledger']]
                if (cp/'training_snapshot.json').exists():required.append(cp/'training_snapshot.json')
            receipt={'passed':True,'controlled':until,'sources':binding,'updates':expected_updates,
                'training_physical_slots':engine.preview['physical_slots'],
                'validation_physical_slots':len(list((folder/'validation').glob('s*/*.json')))*3000,
                'outputs':{p.relative_to(ROOT).as_posix():sha(p) for p in required},
                'endpoint_tests_opened':False,'wall_seconds_this_session':time.perf_counter()-started,
                'gate':read(root/'gate_5k.json'),'automatic_continuation':False}
            write(root/f'complete_{until}.json',receipt)
            publish(root,engine,'stopped_5k_gate' if until==5000 else 'complete_20k_stop',started)
            return {k:v for k,v in receipt.items() if k not in ['sources','outputs']}
        except BaseException as exc:
            if engine is not None:
                if safe:
                    commit(engine,folder,binding,root,'interrupted' if isinstance(exc,KeyboardInterrupt) else 'error_safe_boundary')
                    snapshot(engine,folder)
                publish(root,engine,'interrupted' if isinstance(exc,KeyboardInterrupt) else 'error',started)
            write(root/'last_error.json',{'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()})
            raise
