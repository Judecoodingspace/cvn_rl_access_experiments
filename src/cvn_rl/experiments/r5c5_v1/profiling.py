"""W6 isolated full-work-package timing and separate native memory probes."""
import copy
import csv
import gc
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from collections import deque
import numpy as np
import psutil
import torch
from . import protocol, workloads
from .history import ReportCache, CausalHistory, telemetry_samples
from .messages import encode, BS_ID
from .physics_stream import physical_entry, StreamingPhysics
from .state import build_state
from .local_actor import FrozenLocalActor
from .validation_w3 import load_dqi
from .validation_w4 import load_occupancy, parent_root


def dependencies(dqi, occ):
    return dict(dqi_weights=dqi.meta['weights_sha256'], dqi_preprocessing=dqi.meta['preprocessing']['hash'],
        occupancy_weights=occ.meta['weights_sha256'],r_ref_mbps=dqi.meta['preprocessing']['r_ref_mbps'])


def actor_folder(actor_root, case, name):
    cid = case['source_condition'] if case['source_condition']!='cost_only' else case['profiling_id']
    parent = actor_root/'pilot_actors'/f'{cid}_{name}_seed1'
    marker = protocol.read_json(parent/'completed.json')
    folder = parent/marker['attempt']
    if protocol.file_hash(folder/'task_manifest.json') != marker['manifest_sha256']:
        raise ValueError('actor completion manifest mismatch')
    manifest = protocol.read_json(folder/'task_manifest.json')
    for file in ('policy/policy.pt','policy/policy_meta.json'):
        if protocol.file_hash(folder/file)!=manifest['files'][file]: raise ValueError('actor sealed policy mismatch')
    return folder/'policy'


def server_fixture(entry, case, dqi, occ):
    n,m=case['num_vehicles'],case['num_channels']
    bw=np.resize(np.asarray(entry['physics']['bandwidth_mhz']),m)
    fd=entry['physics']['reference_max_speed_kmh']/3.6*entry['physics']['carrier_hz']/3e8
    cache=ReportCache(n,bw,fd); history=CausalHistory(bw); idle=deque(maxlen=50)
    stream=StreamingPhysics(physical_entry(entry,m,case['regime']),600123,320,n,'test',0,32)
    batches=[]; cams=[]; base=None; last=None
    for chunk in stream:
        for i in range(chunk.slots):
            slot=chunk.start_slot+i; now=(slot+1)*1000
            row={k:np.array(a[i],copy=True) for k,a in chunk.arrays.items()}
            idle.append((~row['occupancy']).astype(np.float32))
            if now%10000==0:
                wires=[encode('telemetry',s.sequence,s.source_slot*1000,s.vehicle_id,m,
                    snr=s.snr_db,rss=s.rss_dbm,doppler=s.doppler_hz,valid=s.valid)
                    for s in telemetry_samples(row,slot,now)]
                if now==300000: base=cache
                if now>=310000: batches.extend(wires)
                cache,agg=workloads.aggregation(cache,wires,now)
                history.schedule_aggregation(agg,now)
            if now==300000:
                cams=[encode('cam',3,slot*1000,v,m,position=row['position_m'][v]) for v in range(n)]
                cam={v:dict(sequence=2,timestamp_us=199000,position=row['position_m'][v].astype(np.float32)) for v in range(n)}
            history.append(now)
            last=row
    caps=workloads.cap(entry,cam,cams,stream.pu,0,320000)[1]
    dq=workloads.dqi(history,dqi,320000,0)[0]
    theta=workloads.occupancy(idle,occ,320000,0)
    local=dict(now_us=320000,r_ref=dqi.meta['preprocessing']['r_ref_mbps'],
        sensing=last['sensing_idle'].tolist(),previous_rate=last['overlay_rate_mbps'].tolist() if 'overlay_rate_mbps' in last else None,
        wires={w.kind:w.data.hex() for w in (caps[0],dq,theta)},cap_wires=[w.data.hex() for w in caps],dependencies=dependencies(dqi,occ))
    # Previous local CQI is measured from the completed row, never the current/future slot.
    rate_key=next((k for k in ('overlay_rate_mbps','overlay_rate','overlay_rates_mbps') if k in last),None)
    if rate_key: local['previous_rate']=last[rate_key].tolist()
    else:
        # Explicit legal neutral initialization when no previous own transmission occurred.
        local['previous_rate']=np.zeros((n,m)).tolist()
    return dict(cache=base,history=history,idle=idle,batches=batches,cam=cam,cams=cams,pu=stream.pu,local=local)


def server_functions(entry,case,fix,dqi,occ):
    n=case['num_vehicles']
    funcs={}
    for count in (0,1,n,2*n):
        funcs[f'aggregation_messages_{count}']=lambda count=count:workloads.aggregation(fix['cache'],fix['batches'][:count],320000)
    for count in (0,n):
        funcs[f'cap_messages_{count}']=lambda count=count:workloads.cap(entry,fix['cam'],fix['cams'][:count],fix['pu'],0,320000)
    funcs['dqi_full_B1']=lambda:workloads.dqi(fix['history'],dqi,320000,0)
    funcs['occupancy_full_BM']=lambda:workloads.occupancy(fix['idle'],occ,320000,0)
    x=fix['history'].window(320000).reshape(200,4*dqi.channels)
    tensor=torch.as_tensor(((x-dqi.mean)/dqi.std)[None],device=dqi.device)
    idle=torch.as_tensor(np.stack(fix['idle']).T[:,:,None].copy(),device=occ.device)
    def forward(model,x):
        with torch.inference_mode(): return model(x)
    funcs['dqi_resident_forward_diagnostic']=lambda:forward(dqi.model,tensor)
    funcs['occupancy_resident_forward_diagnostic']=lambda:forward(occ.model,idle)
    return funcs


def local_functions(entry,case,actor,fix):
    from .messages import decode
    n,m=case['num_vehicles'],case['num_channels'];now=fix['now_us']
    # Decode inputs once as the actually available cache. RX itself is a separate package.
    cache={k:dict(decode(bytes.fromhex(data),m),available_us=now) for k,data in fix['wires'].items()}
    caches=[dict(cache,cap=dict(decode(bytes.fromhex(data),m),available_us=now)) for data in fix['cap_wires']]
    kwargs=dict(now_us=now,vt=0,vehicles=n,sensing=np.asarray(fix['sensing'][0]),
        previous_rate=np.asarray(fix['previous_rate'][0]),r_ref=fix['r_ref'],cache=cache,
        hol=dict(arrival_us=310000),queue_length=5,last_channel=0,previous_proxy=np.zeros(m),
        last_result=0,cycle=None,backoff=0)
    funcs={};counter=[0]
    for state in entry['profiling']['input_states']:
        for eps in (0.,entry['rl_common']['epsilon_start']):
            def full(state=state,eps=eps):
                v=counter[0]%n;counter[0]+=1
                args=kwargs|dict(vt=v,cache=caches[v],sensing=np.asarray(fix['sensing'][v]),
                    previous_rate=np.asarray(fix['previous_rate'][v]))
                if state=='no_cap': args['cache']={k:r for k,r in caches[v].items() if k!='cap'}
                if state=='backoff': args.update(backoff=2,cycle=dict(failures=1,first_release_us=310000))
                obs,mask=build_state(entry,**args)
                return actor.select(obs,mask,vt=v,slot=320,decision_id=counter[0],epsilon=eps)
            funcs[f'local_full_{state}_epsilon{eps:g}']=full
    obs,mask=build_state(entry,**kwargs)
    rep=actor.encode(obs,0,commit=False)
    def q_forward():
        with torch.inference_mode(): return actor.local(torch.from_numpy(rep[None]))
    funcs['q_forward_B1_diagnostic']=q_forward
    if actor.esn: funcs['esn_update_diagnostic']=lambda:workloads.representation(obs,actor.states[0],actor.win,actor.wres,actor.leak)
    def batch():
        states=[];masks=[]
        for v in range(n):
            s,mk=build_state(entry,**(kwargs|dict(vt=v,cache=caches[v],sensing=np.asarray(fix['sensing'][v]),previous_rate=np.asarray(fix['previous_rate'][v]))))
            states.append(s);masks.append(mk)
        states=np.stack(states)
        if actor.esn:
            candidate=np.tanh(states@actor.win.T+actor.states@actor.wres.T)
            actor.states[:]=(1-actor.leak)*actor.states+actor.leak*candidate
            states=np.concatenate((states,actor.states),axis=1).astype(np.float32)
        with torch.inference_mode(): q=actor.local(torch.from_numpy(states)).numpy().copy()
        q[~np.stack(masks)]=-np.inf
        return q.argmax(axis=1)
    funcs['batchN_full_throughput_only']=batch
    # Recover encoded Wire using the codec; Wire dataclass is not constructed from guesses.
    for kind,data in fix['wires'].items():
        decoded=decode(bytes.fromhex(data),m)
        fields={k:decoded[k] for k in {'cap':('cap',),'dqi':('raw','rho'),'theta':('theta',)}[kind]}
        wire=encode(kind,decoded['sequence'],decoded['timestamp_us'],BS_ID,m,**fields)
        funcs[f'rx_{kind}_full']=lambda wire=wire:workloads.receive(wire,m,None,now)
    return funcs


def statistics(rounds):
    flat=np.asarray(rounds).reshape(-1)
    tails=[float(np.quantile(row,.95)) for row in rounds]
    return dict(samples=len(flat),rounds=len(rounds),calls_per_round=len(rounds[0]),
        p50_us=float(np.quantile(flat,.5)),p95_us=float(np.quantile(flat,.95)),
        mean_us=float(flat.mean()),maximum_us=float(flat.max()),per_round_p95_us=tails,
        budget_p95_us=max(tails),budget_us=math.ceil(max(tails)))


class RSSProbe:
    def __init__(self,interval):
        self.process=psutil.Process();self.interval=interval;self.samples=[];self.stop=threading.Event()
    def sample(self): self.samples.append((time.perf_counter_ns(),self.process.memory_info().rss))
    def __enter__(self):
        self.sample()
        def loop():
            while not self.stop.wait(self.interval): self.sample()
        self.thread=threading.Thread(target=loop,daemon=True);self.thread.start();return self
    def __exit__(self,*args):
        self.stop.set();self.thread.join();self.sample()
    def result(self):
        baseline=self.samples[0][1];peak=max(x[1] for x in self.samples)
        return dict(rss_baseline_bytes=baseline,rss_sampled_peak_bytes=peak,
            rss_peak_increment_bytes=peak-baseline,samples=len(self.samples),interval_ms=self.interval*1000,
            limitation='10ms sampling can miss short RSS peaks; baseline includes interpreter and loaded libraries')


def worker(request_path):
    request=protocol.read_json(request_path);value=protocol.read_json(Path(request['root'])/'resolved_protocol.json')
    if request['protocol_hash']!=value['protocol_hash']: raise ValueError('worker protocol mismatch')
    protocol.verify_protected(value['source_hashes'])
    entry=value['entry'];case=request['case'];folder=Path(request['folder']);root=protocol.output_root(entry)
    role=request['role'];mode=request['mode'];threads=4 if role=='server' else 1
    torch.set_num_threads(threads);torch.set_num_interop_threads(1)
    from threadpoolctl import threadpool_limits,threadpool_info
    with threadpool_limits(limits=threads,user_api='blas'):
        gc.collect();cold=time.perf_counter();baseline=psutil.Process().memory_info().rss
        device=value['devices']['server'] if role=='server' else 'cpu'
        gpu=device.startswith('cuda')
        if gpu:
            torch.cuda.init()
            torch.cuda.reset_peak_memory_stats(device)
        if role=='server':
            dqi=load_dqi(parent_root(request['dqi_root']),entry,case['num_channels'],device)
            occ=load_occupancy(request['occupancy_root'],entry,device)
            fix=server_fixture(entry,case,dqi,occ)
            funcs=server_functions(entry,case,fix,dqi,occ)
            identity=dependencies(dqi,occ)
            if mode=='timing': protocol.write_json(folder.parent/'local_fixture.json',fix['local'],root)
        else:
            fix=protocol.read_json(folder.parent/'local_fixture.json')
            actor=FrozenLocalActor(entry,actor_folder(parent_root(request['actor_root']),case,role),
                case['num_vehicles'],case['num_channels'],role,fix['dependencies'])
            funcs=local_functions(entry,case,actor,fix)
            identity=dict(policy_sha256=actor.meta['weights_sha256'],dependencies=actor.meta['dependencies'])
        if gpu: torch.cuda.synchronize(device)
        cold_seconds=time.perf_counter()-cold;gc.collect()
        result=dict(mode=mode,role=role,case=case,protocol_hash=value['protocol_hash'],identity=identity,
            device=device,torch_threads=torch.get_num_threads(),blas=threadpool_info(),
            cold_setup_seconds=cold_seconds,preload_rss_bytes=baseline,research_evidence=False,
            memory_scope='frozen deployed models, bounded history/cache, input/output buffers; no optimizer/target/replay or historical event ledger',
            cpu_scope='one host process; local retains N private reservoir contexts sharing frozen policy weights')
        if mode=='timing':
            rows=[];summary={};cfg=entry['profiling']
            for name,fn in funcs.items():
                rounds=[]
                for r in range(cfg['rounds']):
                    for _ in range(cfg['warmup_calls']): fn()
                    elapsed=[]
                    for i in range(cfg['measured_calls']):
                        if gpu: torch.cuda.synchronize(device)
                        start=time.perf_counter_ns();out=fn()
                        if gpu: torch.cuda.synchronize(device)
                        us=(time.perf_counter_ns()-start)/1000
                        elapsed.append(us);del out
                    rounds.append(elapsed)
                    rows.extend(dict(workload=name,round=r,call=i,elapsed_us=us) for i,us in enumerate(elapsed))
                summary[name]=statistics(rounds)
                print(f'{case["profiling_id"]} {role} {name}: p95budget={summary[name]["budget_us"]}us',flush=True)
            protocol.write_csv(folder/'raw_calls.csv',rows,root)
            result['workloads']=summary
        else:
            if gpu:
                result['cold_setup_cuda_allocated_peak_bytes']=torch.cuda.max_memory_allocated(device)
                result['cold_setup_cuda_reserved_peak_bytes']=torch.cuda.max_memory_reserved(device)
            # Sampling cannot contaminate timing: this process produces memory evidence only.
            if gpu:
                torch.cuda.synchronize(device);torch.cuda.reset_peak_memory_stats(device)
                gpu_base=dict(allocated=torch.cuda.memory_allocated(device),reserved=torch.cuda.memory_reserved(device))
            with RSSProbe(entry['profiling']['rss_sample_interval_ms']/1000) as probe:
                for _ in range(300):
                    for name,fn in funcs.items():
                        if 'diagnostic' not in name and 'throughput' not in name: out=fn();del out
                if gpu: torch.cuda.synchronize(device)
            result['memory']=probe.result()
            result['memory']['rss_increment_over_preload_bytes']=max(0,result['memory']['rss_sampled_peak_bytes']-baseline)
            if gpu:
                result['memory'].update(cuda_baseline=gpu_base,
                    cuda_allocated_peak_bytes=torch.cuda.max_memory_allocated(device),
                    cuda_reserved_peak_bytes=torch.cuda.max_memory_reserved(device),
                    cuda_scope='PyTorch allocator only; driver/context and other apps excluded')
            else: result['memory']['cuda_allocated_peak_bytes']=result['memory']['cuda_reserved_peak_bytes']=0
        protocol.write_json(folder/'result.json',result,root)
    return result


def calibrate(case,results):
    server=results['server']['workloads']
    cap=max(v['budget_us'] for k,v in server.items() if k.startswith('cap_messages_'))
    aggregation=max(v['budget_us'] for k,v in server.items() if k.startswith('aggregation_messages_'))
    actors={name:max(v['budget_us'] for k,v in results[name]['workloads'].items() if k.startswith('local_full_'))
            for name in protocol.AGENTS}
    rx={kind:max(results[name]['workloads'][f'rx_{kind}_full']['budget_us'] for name in protocol.AGENTS)
        for kind in ('cap','dqi','theta')}
    return dict(case=case,server_us=dict(aggregation=aggregation,cap=cap,dqi=server['dqi_full_B1']['budget_us'],
        occupancy=server['occupancy_full_BM']['budget_us'],rx=rx),local_us=actors,
        maximum_profiled_aggregation_messages=2*case['num_vehicles'],maximum_profiled_cam_messages=case['num_vehicles'])


def check(value,*,dqi_root,occupancy_root,actor_root,resume=False):
    if value['entry']['execution_scope']!='pilot': raise ValueError('W6 pilot scope required')
    root=protocol.output_root(value['entry']);results={};budgets={};total=54;completed=0
    protocol.verify_protected(value['source_hashes'])
    visible=[]
    for process in psutil.process_iter(['pid','name','cmdline']):
        try:
            args=process.info.get('cmdline') or []
            if 'python' in (process.info.get('name') or '').lower():
                tokens=set(args)
                active=bool(tokens & {'check-w5','train-predictors','train-occupancy'})
                visible.append(dict(pid=process.pid,name=process.info['name'],known_training_command=active))
                if active: raise ValueError('external training is active; postpone profiling without terminating it')
        except (psutil.NoSuchProcess,psutil.AccessDenied): pass
    try:
        gpu_background=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader'],capture_output=True,text=True,timeout=10).stdout.strip()
    except (OSError,subprocess.SubprocessError): gpu_background='unavailable'
    protocol.write_json(root/'profiling_environment.json',dict(visible_python_processes=visible,gpu_background=gpu_background,
        limitation='WDDM desktop/background GPU attribution is incomplete; no other applications are terminated'),root)
    parents=[parent_root(p) for p in (dqi_root,occupancy_root,actor_root)]
    guard={str(p):protocol.file_hash(p) for parent in parents for p in parent.rglob('*') if p.is_file()}
    for case in protocol.profile_cases(value['entry']):
        cid=case['profiling_id'];results[cid]={}
        for mode in ('timing','memory'):
            for role in ('server',*protocol.AGENTS):
                folder=root/'profiles'/cid/f'{role}_{mode}';folder.mkdir(parents=True,exist_ok=True)
                request=dict(root=str(root),folder=str(folder),protocol_hash=value['protocol_hash'],case=case,role=role,mode=mode,
                    dqi_root=str(parents[0]),occupancy_root=str(parents[1]),actor_root=str(parents[2]))
                req=folder/'request.json';output=folder/'result.json';marker=folder/'completed.json'
                if resume and marker.exists():
                    saved=protocol.read_json(marker)
                    if saved['request_hash']!=protocol.digest(request) or saved['result_hash']!=protocol.file_hash(output):
                        raise ValueError('profile completed identity/hash mismatch')
                    if mode=='timing' and saved['raw_hash']!=protocol.file_hash(folder/'raw_calls.csv'): raise ValueError('raw calls changed')
                else:
                    if output.exists() or req.exists(): raise ValueError('incomplete profile attempt; use a fresh root')
                    protocol.write_json(req,request,root)
                    with (folder/'worker.log').open('w',encoding='utf-8') as log:
                        env=os.environ.copy();env['PYTHONPATH']=str(protocol.ROOT/'src')
                        proc=subprocess.Popen([sys.executable,'-m',__name__,'--worker',str(req)],cwd=protocol.ROOT,
                            env=env,stdout=log,stderr=subprocess.STDOUT)
                        protocol.write_json(folder/'running.json',dict(pid=proc.pid,request_hash=protocol.digest(request)),root)
                        code=proc.wait()
                    if code: raise ValueError(f'profile worker failed ({code}): {folder}/worker.log')
                    protocol.write_json(marker,dict(request_hash=protocol.digest(request),result_hash=protocol.file_hash(output),
                        raw_hash=protocol.file_hash(folder/'raw_calls.csv') if mode=='timing' else None),root)
                item=protocol.read_json(output)
                if mode=='timing': results[cid][role]=item
                completed+=1
                protocol.write_json(root/'w6_progress.json',dict(completed=completed,total=total,latest=f'{cid}/{role}/{mode}',
                    preflight_passed=False,research_evidence=False),root)
                print(f'W6 {completed}/{total}: {cid} {role} {mode}',flush=True)
        budgets[cid]=calibrate(case,results[cid])
    budget=dict(kind='r5c5_compute_budget_v1',stage='pilot',research_evidence=False,formal_use_allowed=False,
        protocol_hash=value['protocol_hash'],statistic='ceil(max per-round full-work-package p95); max over prescribed states; never sum substages',
        profiles={cid:{role:protocol.file_hash(root/'profiles'/cid/f'{role}_timing/result.json') for role in ('server',*protocol.AGENTS)} for cid in results},
        cases=budgets)
    budget['budget_hash']=protocol.digest(budget)
    protocol.write_json(root/'compute_budget.json',budget,root)
    from .validation_w6 import integration,resource_budget
    integrated=integration(value,budget,parents)
    resources=resource_budget(value,budget,parents[2])
    assert all(protocol.file_hash(Path(p))==sha for p,sha in guard.items())
    protocol.verify_protected(value['protected_hashes'])
    report=dict(level='W6_pilot_calibration_only',w6_checks_passed=True,preflight_passed=False,research_evidence=False,
        protocol_hash=value['protocol_hash'],budget_hash=budget['budget_hash'],isolated_processes=completed,
        read_only_parent_files_verified=len(guard),integration=integrated,resources=resources,
        limitations=['Pilot models only: formal checkpoints require recalibration before RL execution freeze',
            'Host CPU B1 is a deployment proxy, not an on-vehicle hardware measurement',
            'WDDM desktop GPU background cannot be fully attributed; synchronized wall time includes host scheduling',
            'Memory probes retain fixed inputs and N contexts, not offline replay/full historical ledgers',
            'Finite observation cannot prove FIFO stability or formal storage sufficiency'])
    protocol.write_json(root/'w6_validation.json',report,root)
    return report


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--worker',required=True)
    worker(parser.parse_args().worker)
