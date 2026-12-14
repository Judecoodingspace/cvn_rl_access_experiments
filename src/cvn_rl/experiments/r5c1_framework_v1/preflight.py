"""The registered, finite P6 technical workload. Never invokes formal RL train."""
import copy
import gc
import os
from pathlib import Path
import time
import numpy as np
import torch
from cvn_rl.agents.torch_agents import Transition
from .protocol import ROOT, DOC, CONTRACT, PLAN, ROWS, PURPOSE, runtime, contract, read, write, sha, inside, seed, tree_hash
from .sources import manifest, verify_manifest, verify_existing
from .runner import paths, writer, build, prepared, asset_hashes, ensure_evaluation
from .checkpoint import save, load
from .cost import check_resources, disk_bytes, rss_bytes, profile, storage_bound
from .data import audit_archives
from .predictors import T00, load_shared
from .schemas import frozen, DecisionContext, ActionProposal, CompletedTransition

SEEDS=(65105001,65105002)


def state_hash(engine):
    """Full continuation identity, omitting only nondeterministic timers/probes."""
    state=engine.__getstate__()
    state.pop('preflight_tracking',None)
    state['costs']={}
    if state['env'] is not None:
        state['env'].last_control_seconds=0.
    return tree_hash(state)


def progress(root,phase,**fields):
    value={'stage':'technical','research_evidence':False,'phase':phase,
           'time_local':time.strftime('%Y-%m-%dT%H:%M:%S%z'),
           'contract_sha256':sha(CONTRACT),'resources':check_resources(root),**fields}
    write(root/'progress.json',value)
    return value


def step(engine):
    active=engine.t>=engine.passive
    label='passive' if not active else ('warmup' if engine.row=='B1' and engine.controlled<5000 else
          'actor_fill' if engine.row=='B1' and engine.controlled<5128 else
          'actor_steady' if engine.row=='B1' else 'active')
    begin=time.perf_counter(); result=engine.step(); elapsed=time.perf_counter()-begin
    value=engine.preflight_tracking['phases'].setdefault(label,{'slots':0,'seconds':0.})
    value['slots']+=1; value['seconds']+=elapsed
    return result


def commit(folder,engine,sources,root):
    sequence=read(folder/'commit.json')['sequence']+1 if (folder/'commit.json').exists() else 1
    begin=time.perf_counter(); peak=[]
    meta=save(folder,engine,sequence,sources,observer=lambda phase:peak.append(dict(phase=phase,**check_resources(root))))
    return {'seconds':time.perf_counter()-begin,'bytes':(folder/meta['payload']).stat().st_size,
            'transaction_observations':peak,'sequence':sequence,'payload_sha256':meta['payload_sha256']}


def continuation_probe(engine,folder,sources,root,har=False):
    receipt=commit(folder,engine,sources,root)
    restored,_=load(folder); begin=time.perf_counter()
    if har:
        engine.drain_har(32); restored.drain_har(32)
        actual=32
    else:
        left=[step(engine) for _ in range(32)]
        right=[step(restored) for _ in range(32)]
        if tree_hash(left)!=tree_hash(right):
            raise AssertionError('32-slot resumed execution differs')
        actual=32
    if state_hash(engine)!=state_hash(restored):
        raise AssertionError('full continuation state differs after recovery')
    return {'kind':'HAR_updates' if har else 'physical_slots','subsequent':actual,
            'exact':True,'extra_replay_work':actual,'followup_wall_seconds':time.perf_counter()-begin,
            'checkpoint':receipt}


def learner_report(engine):
    if engine.row=='A1':
        return [{'q_updates':a.q_updates,'online_updates':a.online_updates,'windows':len(a.windows),
                 'negative_Q_choices':a.negative_Q_choices} for a in engine.agents.members]
    if engine.row=='B1':
        return [{'raw':len(a.raw),'latent':len(a.replay),'HAR_updates':a.har_updates,
                 'DDPG_updates':a.ddpg_updates,'representation_drift':a.drift,'losses':a.last_losses}
                for a in engine.agents.members]
    a=engine.agents.members[0]
    return [{'replay':len(a.core.replay),'updates':a.updates,'last_clock':a.last_clock}]


def weight_identity(engine):
    names=(['model'] if engine.row=='A1' else ['har','actor','critic','target_actor','target_critic']
           if engine.row=='B1' else [])
    if names:
        return [{name:tree_hash(getattr(a,name).state_dict()) for name in names} for a in engine.agents.members]
    a=engine.agents.members[0]
    return [{name:tree_hash(getattr(a.core,name).state_dict()) for name in ['q_net','target_net']}]


def train_task(root,assets,row,s,sources):
    folder=root/'tasks'/row/str(s); active=folder/'active'
    if (folder/'T2.json').exists():
        result=read(folder/'T2.json'); verify_manifest(result['sources']); verify_manifest(result['assets'])
        engine,_=load(active)
        return engine,result
    if (active/'commit.json').exists():
        engine,_=load(active)
    else:
        engine=build(row,s,assets,True)
        engine.preflight_tracking={'phases':{},'recovery':[],'slot_probe_done':False,'har_probes':[],
                                   'weights_before':weight_identity(engine),
                                   'checkpoint_times':[]}
        engine.start(s,5200,200,None,'technical_preflight')
        commit(active,engine,sources,root)
    while engine.controlled<5200 or engine.har_remaining:
        tracking=engine.preflight_tracking
        if engine.har_remaining:
            done=10000-engine.har_remaining
            if done in [100,1000] and done not in tracking['har_probes']:
                tracking['recovery'].append(continuation_probe(engine,active,sources,root,True))
                tracking['har_probes'].append(done)
            else:
                # Stop on the first/1000th-update probe boundary without changing the HAR recipe.
                target=100 if done<100 else 1000 if done<1000 else 10000
                engine.drain_har(min(100,target-done))
            tracking['checkpoint_times'].append(commit(active,engine,sources,root))
            progress(root,'T2_HAR',row=row,seed=s,controlled=engine.controlled,remaining=engine.har_remaining)
            continue
        if engine.t==engine.slots:
            if engine.controlled!=5000:
                raise AssertionError('unexpected technical episode boundary')
            tracking['first_episode_counts']=engine.total.export()
            engine.start(SEEDS[1] if s==SEEDS[0] else SEEDS[0],5200,200,None,'technical_preflight')
        if engine.controlled==500 and not tracking['slot_probe_done']:
            tracking['recovery'].append(continuation_probe(engine,active,sources,root))
            tracking['slot_probe_done']=True
        else:
            step(engine)
        if engine.t==engine.slots or (engine.t>engine.passive and engine.controlled%500==0):
            tracking['checkpoint_times'].append(commit(active,engine,sources,root))
        if engine.t%100==0:
            progress(root,'T2',row=row,seed=s,controlled=engine.controlled,local_t=engine.t)
    if engine.t!=400 or engine.slots!=5200 or engine.episode_index!=2 or any(x is None for x in engine.pending):
        raise AssertionError('second episode must pause with live nonterminal pending transitions')
    report=learner_report(engine)
    after=weight_identity(engine)
    if not all(all(value!=after[v][name] for name,value in entry.items())
               for v,entry in enumerate(tracking['weights_before'])):
        raise AssertionError('required predictor/learner/target weights did not actually change')
    if row=='B1' and not all(x['HAR_updates']==1000 and x['DDPG_updates']>0 and x['latent']>=128 for x in report):
        raise AssertionError('T2 never reached real HAR/DDPG learning')
    if row in ['A2','B2'] and not report[0]['updates']:
        raise AssertionError('T2 never updated DDQN')
    tracking['checkpoint_times'].append(commit(active,engine,sources,root))
    result={'passed':True,'row':row,'seed':s,'controlled':engine.controlled,
            'passive_slots':400,'consumed_slots':5600,'second_episode_terminal_faked':False,
            'learners':report,'weights_after':after,'tracking':tracking,'costs':engine.costs,
            'signals':engine.signal_requirements,'second_episode_counts':engine.total.export(),
            'sources':sources,'assets':asset_hashes(assets),'stage':'technical','research_evidence':False}
    write(folder/'T2.json',result)
    return engine,result


def har_100_probe(engine,folder,sources,root):
    clone=copy.deepcopy(engine)
    clone.har_target=100; clone.har_remaining=1000; clone.har_vehicle=0
    old=[a.har_updates for a in clone.agents.members]
    begin=time.perf_counter(); clone.drain_har(32)
    receipt=continuation_probe(clone,folder,sources,root,True)
    while clone.har_remaining:
        clone.drain_har(100)
        progress(root,'HAR_100_clone',row=engine.row,remaining=clone.har_remaining)
    if [a.har_updates-n for a,n in zip(clone.agents.members,old)]!=[100]*10:
        raise AssertionError('subsequent HAR block did not execute 100 minibatches per VT')
    return {'updates_per_VT':100,'updates_total':1000,'wall_seconds_including_probe':time.perf_counter()-begin,
            'recovery':receipt,'research_evidence':False}


def evaluation_interruption_probe(engine,s):
    """Consume an abandoned partial clone; the parent and committed receipts survive."""
    from .engine import Engine
    before=state_hash(engine)
    clone=Engine.__new__(Engine); clone.__dict__.update(engine.__dict__)
    clone.agents=engine.agents.evaluation_clone(s,engine.controlled)
    clone.guide=copy.deepcopy(engine.guide); clone.training=False; clone.costs={}; clone.signal_requirements={}
    clone.har_remaining=0; clone.har_target=0; clone.env=None
    clone.start(s,1000,200,500,'technical_interrupted_evaluation')
    clone.run(250)
    if state_hash(engine)!=before:
        raise AssertionError('abandoned evaluation changed parent')
    return {'abandoned_physical_slots':250,'parent_unchanged':True,'partial_not_committed':True}


def evaluate_task(engine,root,s):
    folder=root/'tasks'/engine.row/str(s); target=SEEDS[1] if s==SEEDS[0] else SEEDS[0]
    receipt=folder/'T3.json'
    if receipt.exists():
        return read(receipt)
    interrupted=evaluation_interruption_probe(engine,target) if engine.row=='A1' and s==SEEDS[0] else None
    begin=time.perf_counter()
    ensure_evaluation(engine,folder,'technical_evaluation',[target],500,0)
    path=folder/'technical_evaluation/s5200'/f'{target}.json'
    identity=sha(path); stamp=path.stat().st_mtime_ns
    ensure_evaluation(engine,folder,'technical_evaluation',[target],500,0)
    if sha(path)!=identity or path.stat().st_mtime_ns!=stamp:
        raise AssertionError('existing committed evaluation was recomputed')
    value=read(path)
    if value['score']['slots']!=500:
        raise AssertionError('T3 score denominator')
    result={'passed':True,'row':engine.row,'seed':target,'consumed_slots':1000,
            'result':value,'wall_seconds':time.perf_counter()-begin,'committed_evaluation_reused':True,
            'interruption':interrupted,'research_evidence':False}
    write(receipt,result)
    return result


def synthetic_context(rng,dimension,vehicle,index,row):
    observation=frozen(rng.random(dimension).astype(np.float32))
    local=frozen(np.ones(11,bool)); mask=np.zeros(21,bool); mask[0]=True
    mask[1 if row=='A2' else 2::2]=True
    if row=='B1':
        mask[:]=True
    return DecisionContext(vehicle,index,index,6000,observation,frozen(mask),local,
                           frozen(rng.integers(0,2,10).astype(bool)),True,frozen(rng.uniform(.2,1,10)))


def fill_capacity(engine,root):
    rng=np.random.default_rng(seed(SEEDS[0],engine.row,purpose='capacity'))
    if engine.row=='A1':
        for a in engine.agents.members:
            a.windows.clear()
            for k in range(2048):
                a.windows.append((rng.integers(0,2,(10,10)).astype(np.float32),rng.integers(0,2,10).astype(np.float32),1,k+10))
            a.table={k:rng.uniform(-1,1,11) for k in range(2048)}
        return {'windows':[len(a.windows) for a in engine.agents.members],'Q_states_per_VT':2048}
    if engine.row in ['A2','B2']:
        a=engine.agents.members[0]; a.core.replay.data.clear(); dimension=77 if engine.row=='A2' else 88
        mask=np.zeros(21,bool); mask[0]=True; mask[1 if engine.row=='A2' else 2::2]=True
        legal=np.flatnonzero(mask)
        for k in range(100000):
            a.core.replay.add(Transition(rng.random(dimension,dtype=np.float32),int(legal[k%len(legal)]),float(rng.uniform(-3,2)),
                rng.random(dimension,dtype=np.float32),bool(k%19==0),mask.copy(),mask.copy()))
            if k%10000==0:
                progress(root,'T5_fill_DDQN',row=engine.row,filled=k)
        return {'DDQN_records':len(a.core.replay)}
    for v,a in enumerate(engine.agents.members):
        a.raw.clear(); a.replay.clear()
        for destination,latent in [(a.raw,False),(a.replay,True)]:
            for k in range(10000):
                state=synthetic_context(rng,54,v,k,'B1'); nxt=synthetic_context(rng,54,v,k+1,'B1')
                action=k%11; power=float(rng.uniform()) if action else 0.
                proposal=ActionProposal(action-1,power,action,rng.uniform(-1,1,8).astype(np.float32) if latent else None)
                destination.append(CompletedTransition(v,state,proposal,float(rng.uniform(-3,2)),nxt,
                                                     bool(k%19==0),power,False))
        progress(root,'T5_fill_HAR',vehicle=v,raw=len(a.raw),latent=len(a.replay))
    return {'HAR_raw':[len(a.raw) for a in engine.agents.members],
            'HAR_latent':[len(a.replay) for a in engine.agents.members]}


def capacity_probe(engine,root,sources):
    folder=root/'capacity'/engine.row; receipt=folder/'result.json'
    if receipt.exists():
        return read(receipt)
    # The loaded object is isolated; synthetic records never enter a T2/final task.
    task=root/'tasks'/engine.row/str(SEEDS[0])/'active'
    stress,_=load(task); full=fill_capacity(stress,root)
    snapshots=[]; begin=time.perf_counter()
    for sequence in [1,2]:
        snapshots.append(commit(folder/'active',stress,sources,root))
    restored,_=load(folder/'active')
    if state_hash(stress)!=state_hash(restored):
        raise AssertionError('full-capacity checkpoint changed contents')
    del restored; gc.collect()
    timings=[]
    for k in range(32):
        started=time.perf_counter()
        if stress.row=='A1':
            for a in stress.agents.members:
                a.update_online(0)
        elif stress.row=='B1':
            for a in stress.agents.members:
                a.learn()
        else:
            a=stress.agents.members[0]
            a.core._update_network()
        timings.append(time.perf_counter()-started)
    har_times=[]
    if stress.row=='B1':
        for k in range(32):
            started=time.perf_counter()
            for a in stress.agents.members:
                a.har_step()
            har_times.append(time.perf_counter()-started)
    result={'passed':True,'row':stress.row,'synthetic':True,'research_evidence':False,'full_counts':full,
            'snapshots':snapshots,'sampled_joint_update_seconds':timings,
            'full_buffer_joint_HAR_update_seconds':har_times,'resources':check_resources(root),
            'wall_seconds':time.perf_counter()-begin,'uncompressed_pickle':True}
    write(receipt,result)
    # Reclaim only the two task-owned generated capacity checkpoint files. Keep measured receipts.
    meta=read(folder/'active/commit.json')
    inside(folder/'active'/meta['payload'],folder/'active').unlink()
    (folder/'active/commit.json').unlink()
    return result


def forecast(t2,t3,t4,capacity,preparation):
    """Measured stage estimates, with full-buffer update probes and explicit limits."""
    predictions=[]
    for row in ROWS:
        samples=[x for x in t2 if x['row']==row]; estimates=[]
        full=capacity[row]; update=float(np.mean(full['sampled_joint_update_seconds']))
        for x in samples:
            phase=x['tracking']['phases']; passive=phase['passive']['seconds']/phase['passive']['slots']
            generation=x['costs']['physical_generation']['seconds']/x['costs']['physical_generation']['calls']
            if row=='B1':
                warm=phase['warmup']['seconds']/5000
                steady=phase['actor_steady']['seconds']/phase['actor_steady']['slots']
                observed_learner=x['costs'].get('learner',{}).get('seconds',0)/max(1,sum(v['DDPG_updates'] for v in x['learners'])/10)
                actor=max(0.,steady-observed_learner)+max(update,observed_learner)
                har=float(np.mean(full['full_buffer_joint_HAR_update_seconds']))
                training=5000*warm+295000*actor+(1000+59*100)*har
            else:
                active=phase['active']['seconds']/phase['active']['slots']
                observed=x['costs'].get('learner' if row!='A1' else 'induced_online',{}).get('seconds',0)
                count=(x['learners'][0]['updates'] if row!='A1' else x['learners'][0]['online_updates'])
                old=observed/max(1,count)
                frequency=75000 if row!='A1' else 30000
                training=300000*active+frequency*max(0.,update-old)
            saves=[r['seconds'] for r in x['tracking']['checkpoint_times']]
            # Formal 600 periodic plus 60 terminal commits, conservative overlap allowance.
            io=660*max(float(np.mean(saves)),max(v['seconds'] for v in full['snapshots']))
            score=[a for a in t3 if a['row']==row]
            per_eval=float(np.mean([a['wall_seconds']/1000 for a in score]))
            evaluation=(18*2000+10*5500)*per_eval
            estimates.append(training+12000*passive+60*generation+io+evaluation)
        predictions.append({'row':row,'per_instance_hours':[v/3600 for v in estimates],
                            'five_repeat_hours_range':[5*min(estimates)/3600,5*max(estimates)/3600]})
    lower=sum(x['five_repeat_hours_range'][0] for x in predictions)
    upper=sum(x['five_repeat_hours_range'][1] for x in predictions)
    return {'method_estimates':predictions,'all_20_hours_range':[lower,upper],
            'shared_preparation_already_spent_seconds':preparation,
            'includes_validation_360_and_final_200':True,
            'limitations':['two technical trajectories only; no runtime confidence interval',
                'full-buffer probes are diverse synthetic records; 72 steady B1 slots are a short timing sample',
                'shared predictor/data preparation measured separately; CPU contention, thermal state and future I/O can change wall time',
                'checkpoint extrapolation uses the larger of T2 mean and full-capacity measured save times; 660 commits conservatively allow terminal overlap'],
            'research_evidence':False}


def formal_asset_audit(assets):
    result={}
    for kind in ['PU','MCP']:
        _,meta=load_shared(assets/'shared_models'/kind,True)
        expected=(59700,29850) if kind=='PU' else (1000000,250000)
        if (meta['train_samples'],meta['val_samples'])!=expected:
            raise ValueError('formal predictor did not use the complete registered data')
        if meta['init_seed']!=(65106002 if kind=='PU' else 65106001):
            raise ValueError('formal predictor seed')
        if kind=='MCP' and len(meta['history'])!=10:
            raise ValueError('MCP must complete the full ten epochs')
        first_best=min(meta['history'],key=lambda value:value['validation'])['epoch']
        if meta['selected_epoch']!=first_best:
            raise ValueError('predictor validation selection rule changed')
        verify_manifest(meta['training_sources'])
        result[kind]=meta
    return result


def run():
    runtime(); root=paths(True); assets=paths(False)
    with writer(root):
        verify_existing(); prepared(assets,True); formal_assets=formal_asset_audit(assets)
        sources=manifest(); hashes=asset_hashes(assets)
        regression=read(root/'monitoring/regression.json')
        if not regression.get('passed') or regression['sources']!=sources:
            raise ValueError('current-source preflight regression evidence required')
        verify_manifest(regression['proof_files'])
        start=root/'protocol/start.json'
        if start.exists():
            old=read(start); verify_manifest(old['sources']); verify_manifest(old['assets'])
            if old['sources']!=sources or old['assets']!=hashes:
                raise ValueError('preflight source/assets changed; preserve evidence and use a reviewed new attempt')
        else:
            write(start,{'sources':sources,'assets':hashes,'contract_sha256':sha(CONTRACT),
                         'plan_sha256':sha(PLAN),'stage':'technical','research_evidence':False})
        progress(root,'T0')
        path=root/'T0.json'
        if not path.exists():
            raw=audit_archives(lambda n,total:progress(root,'T0_archives',verified=n,total=total))
            dqi=T00()(np.zeros((200,40),np.float32))
            if dqi.shape!=(10,) or not np.all(np.isfinite(dqi)):
                raise AssertionError('real T00 forward invalid')
            write(path,{'passed':True,'archives':raw,'T00_actual_forward':dqi.tolist(),'sources':sources})
        if not (root/'T1.json').exists():
            from .offline_training import fit
            tiny={}
            for kind in ['PU','MCP']:
                folder=root/'shared_models'/kind
                if (folder/'meta.json').exists():
                    _,meta=load_shared(folder)
                else:
                    meta=fit(kind,folder,True,lambda state:progress(root,'T1',training=state))
                if meta['stage']!='technical' or meta['updates']<=0 or len(meta['history'])!=2:
                    raise ValueError('T1 requires current-code actual two-epoch technical fitting')
                verify_manifest(meta['training_sources']); tiny[kind]=meta
            write(root/'T1.json',{'passed':True,'actual_fitting':tiny,'sources':sources,
                                'technical_assets_promoted':False})
        t2=[]; t3=[]; t4={}; capacities={}
        for row in ROWS:
            for s in SEEDS:
                e,result=train_task(root,assets,row,s,sources); t2.append(result)
                progress(root,'T3',row=row,seed=s)
                t3.append(evaluate_task(e,root,s))
                if s==SEEDS[0]:
                    target=root/'timing'/f'{row}.json'
                    if target.exists():
                        timing=read(target)
                    else:
                        progress(root,'T4',row=row)
                        timing=profile(e,1000,100); write(target,timing)
                    t4[row]=timing
                    if row=='B1':
                        target=root/'HAR100.json'
                        if not target.exists():
                            write(target,har_100_probe(e,root/'HAR100_checkpoint',sources,root))
                    progress(root,'T5',row=row)
                    capacities[row]=capacity_probe(e,root,sources)
                del e; gc.collect()
        verify_manifest(sources); verify_manifest(hashes); verify_existing()
        counts={'T2':sum(x['consumed_slots'] for x in t2),'T3':sum(x['consumed_slots'] for x in t3),
                'T4':4*1300}
        if counts!={'T2':44800,'T3':8000,'T4':5200}:
            raise AssertionError('registered technical workload drift')
        preparation=sum(read(assets/'shared_models'/kind/'meta.json')['wall_seconds'] for kind in ['PU','MCP'])
        preparation+=read(assets/'shared_models/cqi.json')['wall_seconds']
        estimate=forecast(t2,t3,t4,capacities,preparation)
        if not all(np.isfinite(v) and v>0 for v in estimate['all_20_hours_range']):
            raise AssertionError('runtime extrapolation is not finite and positive')
        write(root/'cost_forecast.json',estimate)
        resource=check_resources(root)
        proof={'schema':'r5c1_real_preflight_v1','passed':True,'stage':'technical','research_evidence':False,
               'contract_sha256':sha(CONTRACT),'plan_sha256':sha(PLAN),'sources':sources,'assets':hashes,
               'regression_sha256':sha(root/'monitoring/regression.json'),
               'gates':{'G1':True,'G2':True,'G3':True,'G4':True,'G5':True},
               'logical_physical_slots':counts,'total_logical_physical_slots':58000,
               'extra_recovery_physical_slots':sum(r['extra_replay_work'] for x in t2 for r in x['tracking']['recovery'] if r['kind']=='physical_slots')+250,
               'extra_HAR_update_probes':sum(r['extra_replay_work'] for x in t2 for r in x['tracking']['recovery'] if r['kind']=='HAR_updates')+32,
               'extra_HAR_subsequent_block_updates':1000,
               'capacity_joint_update_probes_per_row':32,'capacity_HAR_individual_update_probes':320,
               'tasks':[{'row':x['row'],'seed':x['seed'],'controlled':x['controlled']} for x in t2],
               'formal_shared_preparation_seconds':preparation,'formal_predictor_validation':{
                   k:{name:m[name] for name in ['train_samples','val_samples','selected_epoch','updates','model_sha256']}
                   for k,m in formal_assets.items()},'resources':resource,
               'forecast':estimate,'formal_RL_training_started':False,'release_approved':False,
               'G0_adoption_not_certified_by_this_command':True}
        write(root/'preflight_acceptance.json',proof)
        progress(root,'complete',passed=True,logical_physical_slots=58000)
        return {'preflight_passed':True,'root':root.relative_to(ROOT).as_posix(),
                'formal_RL_training_started':False,'release_approved':False,'cost_forecast':estimate}
