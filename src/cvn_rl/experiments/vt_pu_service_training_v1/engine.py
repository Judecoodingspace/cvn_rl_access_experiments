"""Frozen development protocol; pilot and formal jobs have separate namespaces."""
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from cvn_rl.agents.shared_multi import create_shared_agent
from cvn_rl.experiments.r5c2_training_diagnostics.instrumentation import DiagnosticAgent
from cvn_rl.experiments.r5c2_v2.guidance import fill_dqi
from cvn_rl.experiments.vt_pu_joint_protection_pilot_v1 import engine as parent
from cvn_rl.experiments.vt_pu_joint_protection_pilot_v1.protection import calibrated_bundle
from cvn_rl.experiments.vt_pu_joint_protection_pilot_v1.environment import trace_with_cap
from cvn_rl.experiments.vt_pu_robustness_v1 import protocol as original
from cvn_rl.experiments.vt_pu_robustness_v1.guidance import FIELDS, load_predictor
from cvn_rl.experiments.vt_pu_robustness_v1.policies import load_policy, state_hash
from cvn_rl.experiments.vt_pu_robustness_v1.scenarios import world_entry, save_arrays
from cvn_rl.experiments.vt_pu_recovery_pilot_v1.theta import causal_markov_theta, replace_theta
from cvn_rl.simulation.revision_physics import generate, save_bundle, load_bundle
from cvn_rl.simulation.revision_physics_spec import array_hash, digest, file_hash, read_json, write_json
from .environment import ADMISSIONS, make_env, ServiceMetrics

ROOT = original.ROOT; DOC = original.DOC
CONFIG = ROOT/'configs/r2_r02c01_r05c03_vt_pu_service_training_v1.json'
CONTRACT = DOC/'design/service_training_contract_20261015.md'
SERVICE_METRICS = ['admission_ul_mode_feasible_fraction','admission_ul_backlog_feasible_fraction',
    'ul_mean_proxy_bits','ul_mean_actual_bits','ul_service_proxy_mae_bits',
    'ul_below_service_threshold_fraction','ul_zero_service_fraction']
METRICS = list(dict.fromkeys(parent.METRICS+SERVICE_METRICS))


def training_tasks(c, pilot=False):
    seeds = c['policy_seeds'][:1] if pilot else c['policy_seeds']
    return [dict(task_id=f'T_{a}_p{s}', training_admission=a, policy_seed=s,
                 slots=c['pilot_training_slots'] if pilot else c['training_slots'])
            for a in c['admissions'] for s in seeds]


def evaluation_tasks(c, pilot=False):
    seeds = c['policy_seeds'][:1] if pilot else c['policy_seeds']
    evaluations = c['evaluation_seeds'][:1] if pilot else c['evaluation_seeds']
    return [dict(task_id=f'{source}_{a}_{cid}_e{e}_p{s}',policy_source=source,admission=a,
                 condition_id=cid,evaluation_seed=e,policy_seed=s)
            for cid in c['condition_ids'] for e in evaluations
            for source in ['D','T_power_0p2','T_service_3200b']
            for a in c['admissions'] for s in seeds]


def context():
    c = read_json(CONFIG)
    if (c['version']!='vt_pu_service_training_v1' or c['admissions']!=ADMISSIONS
        or c['policy_seeds']!=[1,3,5] or c['training_trace_seeds']!=list(range(894101,894107))
        or c['evaluation_seeds']!=[860101,860113,860125]
        or c['condition_ids']!=['reference_60','joint_margin_2'] or c['training_condition']!='reference_60'
        or (c['training_slots'],c['episode_slots'],c['pilot_training_slots'],c['service_min_bits'],
            c['service_fraction_of_packet'],c['warmup_slots'],c['scored_slots'],c['device'],c['torch_threads'],
            c['checkpoint_every'],c['log_every'])!=(30000,5000,5000,3200,.1,500,5000,'cuda',4,5000,1000)):
        raise ValueError('declared matched-training protocol differs')
    upstream = parent.context()
    verified = parent.read(upstream,upstream['root']/'verification.json')
    frozen = parent.read(upstream,upstream['root']/'pilot_protocol_frozen.json')
    analysis = parent.read(upstream,upstream['root']/'analysis_manifest.json')
    parameters = parent.load_calibration(upstream)
    if not verified['passed'] or verified['records']!=72 or parameters['parameter_hash']!=c['calibration_parameter_hash']:
        raise ValueError('verified frozen OL review / calibrated cap required')
    old_seeds = set(upstream['config']['calibration_fit_seeds']+upstream['config']['calibration_check_seeds']+
                    upstream['base']['config']['evaluation_seeds']+upstream['base']['config']['pilot_seeds'])
    if set(c['training_trace_seeds']) & old_seeds:
        raise ValueError('training/calibration/evaluation seeds overlap')
    protected = {**upstream['protected'],**upstream['sources'],**frozen['prepared_files'],**analysis['outputs']}
    for name in ['verification.json','pilot_protocol_frozen.json','analysis_manifest.json','calibration_frozen.json']:
        p=upstream['root']/name; protected[str(p)]=file_hash(p)
    for task in parent.tasks(upstream['config']):
        p=upstream['root']/'episodes'/f'{task["task_id"]}.json'
        parent.read(upstream,p);protected[str(p)]=file_hash(p)
    sources = {str(p):file_hash(p) for p in [CONFIG,CONTRACT,ROOT/'scripts/vt_pu_service_training_v1.py',
        ROOT/'tests/test_vt_pu_service_training_v1.py',*sorted(Path(__file__).parent.glob('*.py'))]}
    root=(ROOT/c['output_root']).resolve()
    if root!=ROOT/'results/revision_round2/r2_r02c01_r05c03_vt_pu_service_training_v1':
        raise ValueError('isolated output root required')
    ctx=dict(config=c,parent=upstream,base=upstream['base'],root=root,parameters=parameters,
             sources=sources,protected=protected,
             signature=digest(dict(config=c,parent_signature=upstream['signature'],sources=sources,protected_files=protected)))
    check(ctx)
    return ctx


def write(ctx,path,data): return original.signed_write(path,ctx,data)
def read(ctx,path): return original.signed_read(path,ctx)
def check(ctx):
    original.verify_files(ctx['sources']); original.verify_files(ctx['protected'])


def progress(ctx,stage,status,**fields):
    write_json(ctx['root']/'progress.json',dict(stage=stage,status=status,pid=os.getpid(),
        signature=ctx['signature'],updated=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),**fields))


def log(ctx,message):
    print(message,flush=True)
    with (ctx['root']/'run.log').open('a',encoding='utf-8') as f:f.write(message+'\n')


def prepare(ctx):
    path=ctx['root']/'protocol_frozen.json'
    if path.exists():
        frozen=read(ctx,path);original.verify_files(frozen['prepared_files']);check(ctx);return frozen
    if not read(ctx,ctx['root']/'validation.json')['passed']:
        raise ValueError('behavior validation required')
    c=ctx['config']; files={}; training=[]
    predictor=load_predictor(ctx['base'])
    condition=next(x for x in ctx['base']['config']['conditions'] if x['condition_id']==c['training_condition'])
    entry=world_entry(ctx['base']['formal']['entry'],condition)
    for index,seed in enumerate(c['training_trace_seeds']):
        progress(ctx,'prepare','running',completed=index,total=6,current=f'train{seed}')
        folder=ctx['root']/'data'/f'train{seed}'; marker=folder/'case.json'
        if marker.exists():
            meta=read(ctx,marker); original.verify_files(meta['files'])
        else:
            b=generate(entry,seed,c['episode_slots'],10,'vt_pu_service_reference_training')
            save_bundle(folder,b); tr=b.trace()
            fill_dqi(b,tr,predictor,10,dict(scale=1.,rule='exp'),ctx['base']['formal']['entry'])
            tr=replace_theta(tr,causal_markov_theta(tr.occupancy,entry['traffic']['p01'],entry['traffic']['p10'],1,
                                                  start_slot=50),{'source':'P2'})
            arrays={k:getattr(tr,k) for k in FIELDS}; save_arrays(folder/'guidance.npz',arrays)
            meta=write(ctx,marker,dict(seed=seed,slots=b.slots,entry=entry,physical_hash=b.physical_hash(),
                guidance_hash=array_hash(arrays),files={str(folder/n):file_hash(folder/n)
                    for n in ['physical.npz','manifest.json','guidance.npz']}))
        training.append(dict(seed=seed,path=str(folder),physical_hash=meta['physical_hash'],guidance_hash=meta['guidance_hash']))
        files.update(meta['files']);files[str(marker)]=file_hash(marker)
        log(ctx,f'prepared training trace {index+1}/6 seed={seed}')
    cases=[]
    for cid in c['condition_ids']:
        for seed in c['evaluation_seeds']:
            b,tr=parent.parent.case(ctx['parent']['parent'],cid,seed)
            b,margins=calibrated_bundle(b,ctx['parameters']);tr=trace_with_cap(tr,b)
            cases.append(dict(condition_id=cid,evaluation_seed=seed,physical_hash=b.physical_hash(),
                              trace_hash=array_hash({k:v for k,v in vars(tr).items() if isinstance(v,np.ndarray)})))
    write(ctx,ctx['root']/'prepared_cases.json',dict(training=training,evaluation=cases))
    for name,rows in [('training_tasks.csv',training_tasks(c)),('evaluation_tasks.csv',evaluation_tasks(c))]:
        with (ctx['root']/name).open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for name in ['validation.json','prepared_cases.json','training_tasks.csv','evaluation_tasks.csv']:
        p=ctx['root']/name;files[str(p)]=file_hash(p)
    check(ctx)
    result=write(ctx,path,dict(config=c,prepared_files=files,sources=ctx['sources'],protected_files=ctx['protected'],
        training_tasks=6,training_slots_per_task=30000,evaluation_episodes=108,pilot_training_tasks=2,
        pilot_training_slots_per_task=5000,pilot_evaluation_episodes=12,independent_confirmation=False,
        parameters=ctx['parameters'],restart_semantics='completed tasks reusable; unfinished training restarts at step0'))
    progress(ctx,'prepare','completed',completed=6,total=6)
    return result


def load_training_case(ctx,seed):
    folder=ctx['root']/'data'/f'train{seed}'
    meta=read(ctx,folder/'case.json');original.verify_files(meta['files'])
    b=load_bundle(folder);tr=b.trace()
    with np.load(folder/'guidance.npz',allow_pickle=False) as z:
        arrays={k:z[k] for k in z.files}
    if array_hash(arrays)!=meta['guidance_hash']:raise ValueError('guidance hash differs')
    for k,v in arrays.items():getattr(tr,k)[:]=v
    b,margins=calibrated_bundle(b,ctx['parameters'])
    return b,trace_with_cap(tr,b),margins


def new_agent(ctx,seed,training=False):
    c=ctx['config'];e=ctx['base']['formal']['entry']
    os.environ['CVN_RL_DEVICE']=c['device'];torch.set_num_threads(c['torch_threads'])
    if c['device']=='cuda' and not torch.cuda.is_available():raise RuntimeError('configured CUDA unavailable')
    if training:return DiagnosticAgent(e['agent'],10,10,seed,**e['agent_settings'])
    return create_shared_agent(e['agent'],10,10,seed,e['agent_settings'])


def save_checkpoint(ctx,agent,task,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    payload=dict(signature=ctx['signature'],task=task,learning_step=agent.env_steps,
        frozen_parameter_hash=state_hash(agent),q_state=agent.q_net.state_dict(),target_state=agent.target_net.state_dict(),
        win=agent.win,wres=agent.wres,input_dim=agent.input_dim,settings=ctx['base']['formal']['entry']['agent_settings'],
        calibration_parameter_hash=ctx['parameters']['parameter_hash'])
    temporary=path.with_suffix('.partial.pt');torch.save(payload,temporary);temporary.replace(path)
    return dict(path=str(path),file_sha256=file_hash(path),learning_step=agent.env_steps,
                frozen_parameter_hash=payload['frozen_parameter_hash'])


def load_checkpoint(ctx,task,checkpoint):
    if file_hash(checkpoint['path'])!=checkpoint['file_sha256']:raise ValueError('checkpoint file changed')
    x=torch.load(checkpoint['path'],map_location='cpu',weights_only=False)
    if (x['signature']!=ctx['signature'] or x['task']!=task or x['learning_step']!=task['slots']
        or x['input_dim']!=77 or x['settings']!=ctx['base']['formal']['entry']['agent_settings']
        or x['calibration_parameter_hash']!=ctx['parameters']['parameter_hash']):
        raise ValueError('checkpoint provenance differs')
    agent=new_agent(ctx,task['policy_seed']);agent._ensure_initialized(np.zeros((10,77),np.float32))
    agent.q_net.load_state_dict(x['q_state'],strict=True);agent.target_net.load_state_dict(x['target_state'],strict=True)
    for key in ['win','wres']:
        value=np.asarray(x[key],np.float32)
        if value.shape!=getattr(agent,key).shape or not np.isfinite(value).all():raise ValueError('invalid ESN matrix')
        setattr(agent,key,value.copy())
    agent.set_eval_mode(True);agent.q_net.eval();agent.target_net.eval();agent.reset_episode()
    if state_hash(agent)!=x['frozen_parameter_hash'] or state_hash(agent)!=checkpoint['frozen_parameter_hash']:
        raise ValueError('checkpoint parameters failed reload')
    return agent


def train_task(ctx,task,pilot=False):
    out=ctx['root']/('pilot/training' if pilot else 'training')/task['task_id'];marker=out/'result.json'
    if marker.exists():
        r=read(ctx,marker);original.verify_files(r['artifacts'])
        if r['task']!=task or r['train_slots']!=task['slots']:raise ValueError('completed training identity differs')
        return r
    out.mkdir(parents=True,exist_ok=True)
    attempt_file=out/'attempts.json';attempts=read_json(attempt_file) if attempt_file.exists() else []
    # Preserve failed/interrupted attempts for audit instead of overwriting their logs.
    attempt=len(attempts)+1;work=out/f'attempt{attempt}'
    work.mkdir();attempts.append(dict(attempt=attempt,started=datetime.now().isoformat(),restart_from_step=0))
    write_json(attempt_file,attempts)
    agent=new_agent(ctx,task['policy_seed'],True);agent.set_eval_mode(False)
    started=time.perf_counter();checkpoints=[];episodes=[];initial=None;block=ServiceMetrics()
    paths=[work/'updates.csv',work/'behavior.csv'];c=ctx['config']
    with paths[0].open('w',encoding='utf-8',newline='') as uf,paths[1].open('w',encoding='utf-8',newline='') as bf:
        uw=bw=None
        for episode,seed in enumerate(c['training_trace_seeds']):
            b,tr,margins=load_training_case(ctx,seed)
            env=make_env(ctx['base'],tr,b,ctx['parameters'],margins,task['training_admission'],c['service_min_bits'],0)
            obs,infos=env.reset();agent.reset_episode();agent._ensure_initialized(obs)
            if np.any(agent.reservoir_states):raise AssertionError('ESN did not reset')
            if initial is None:initial=state_hash(agent)
            local_steps=0
            while local_steps<b.slots and agent.env_steps<task['slots']:
                backlog=np.array([bool(q) for q in env.queues]);actions=agent.select_actions(obs,infos)
                nxt,reward,done,record=env.step(actions);ni=env.agent_infos()
                agent.last_update=None;agent.observe_batch(obs,actions,reward,nxt,done,infos,ni)
                block.add(env,obs,infos,actions,reward,record,backlog);local_steps+=1
                obs,infos=nxt,ni
                if agent.last_update is not None:
                    if uw is None:uw=csv.DictWriter(uf,fieldnames=list(agent.last_update));uw.writeheader()
                    uw.writerow(agent.last_update)
                step=agent.env_steps
                if step%c['log_every']==0:
                    row=dict(learning_step=step,episode_index=episode,local_slot=local_steps,
                        epsilon=agent._epsilon(),update_count=agent.update_count,
                        **{k:v for k,v in block.metrics().items() if isinstance(v,(int,float)) or v is None})
                    if bw is None:bw=csv.DictWriter(bf,fieldnames=list(row));bw.writeheader()
                    bw.writerow(row);uf.flush();bf.flush();block=ServiceMetrics()
                    progress(ctx,'pilot_train' if pilot else 'train','running',current=task['task_id'],
                        learning_step=step,total_slots=task['slots'],elapsed_seconds=time.perf_counter()-started,attempt=attempt)
                    log(ctx,f'{"pilot" if pilot else "formal"} {task["task_id"]} {step}/{task["slots"]} updates={agent.update_count}')
                if step%c['checkpoint_every']==0:
                    checkpoints.append(save_checkpoint(ctx,agent,task,work/f'step{step:05}.pt'))
            if local_steps!=b.slots or not done:raise AssertionError('short training episode must terminate exactly')
            episodes.append(dict(trace_seed=seed,slots=local_steps,terminal=done,replay_size=len(agent.replay),
                terminal_unfinished_packets=sum(len(q) for q in env.queues),unfinished_counted_as_overflow=False,
                physical_hash=b.physical_hash()))
            if agent.env_steps==task['slots']:break
    if agent.env_steps!=task['slots'] or not agent.update_count or initial==state_hash(agent):
        raise AssertionError('training budget/update failed')
    if checkpoints[-1]['learning_step']!=task['slots']:raise AssertionError('final checkpoint missing')
    r=dict(task=task,train_slots=agent.env_steps,update_count=agent.update_count,initial_parameter_hash=initial,
        final_parameter_hash=state_hash(agent),checkpoints=checkpoints,episodes=episodes,
        training_seconds=time.perf_counter()-started,pilot=pilot,attempt=attempt,
        replay_size=len(agent.replay),artifacts={str(p):file_hash(p) for p in paths})
    r['artifacts'].update({cp['path']:cp['file_sha256'] for cp in checkpoints})
    reloaded=load_checkpoint(ctx,task,checkpoints[-1])
    if state_hash(reloaded)!=r['final_parameter_hash'] or reloaded.env_steps or len(reloaded.replay):
        raise AssertionError('checkpoint reload not frozen/clean')
    agent.close();return write(ctx,marker,r)


def evaluation_case(ctx,cid,seed):
    b,tr=parent.parent.case(ctx['parent']['parent'],cid,seed)
    b,margins=calibrated_bundle(b,ctx['parameters']);tr=trace_with_cap(tr,b)
    expected=next(x for x in read(ctx,ctx['root']/'prepared_cases.json')['evaluation']
                  if x['condition_id']==cid and x['evaluation_seed']==seed)
    if b.physical_hash()!=expected['physical_hash'] or array_hash({k:v for k,v in vars(tr).items()
            if isinstance(v,np.ndarray)})!=expected['trace_hash']:
        raise ValueError('shared evaluation input changed')
    return b,tr,margins


def evaluate_episode(ctx,agent,b,tr,margins,admission):
    started=time.perf_counter();warmup=ctx['config']['warmup_slots']
    env=make_env(ctx['base'],tr,b,ctx['parameters'],margins,admission,ctx['config']['service_min_bits'],warmup)
    obs,infos=env.reset();agent.reset_episode();agent.set_eval_mode(True);before=state_hash(agent)
    counter=ServiceMetrics();hashes={k:hashlib.sha256() for k in ['actions','service','queue','reward','observations','masks']}
    executed=hashlib.sha256()
    for t in range(b.slots):
        if t==warmup:
            carry=sum(sum(p[1]<warmup for p in q) for q in env.queues)
            carry_bits=np.array([sum(p[0] for p in q if p[1]<warmup) for q in env.queues])
        backlog=np.array([bool(q) for q in env.queues]);actions=agent.select_actions(obs,infos)
        nxt,reward,_,record=env.step(actions)
        for key,value in dict(actions=actions,service=record['served_bits'],queue=record['queue_lengths'],
                reward=reward,observations=obs,masks=np.stack([i['action_mask'] for i in infos])).items():
            hashes[key].update(np.ascontiguousarray(value).tobytes())
        executed.update(np.ascontiguousarray(record['executed_actions']).tobytes())
        if t>=warmup:counter.add(env,obs,infos,actions,reward,record,backlog)
        obs,infos=nxt,env.agent_infos()
    r=counter.metrics();carryout=sum(len(q) for q in env.queues)
    if r['generated_packets']+carry!=r['dropped_packets']+r['completed_packets']+carryout:
        raise AssertionError('scored packet ledger imbalance')
    pending=np.array([sum(p[0] for p in q) for q in env.queues]);v=counter.vehicle
    residual=v['arrivals']*32000+carry_bits-v['drops']*32000-v['served_bits']-pending
    np.testing.assert_allclose(residual,0,rtol=0,atol=1e-4)
    if state_hash(agent)!=before or agent.env_steps or len(agent.replay):raise AssertionError('evaluation learned')
    if r['ol_reviewed_transmissions']!=r['overlay_transmissions'] or r['review_report_count']<=0:
        raise AssertionError('OL review inactive')
    if r['selected_ol_mean_busy_posterior'] is not None and r['selected_ol_mean_busy_posterior']>.005+1e-12:
        raise AssertionError('OL posterior gate bypassed')
    scored_seconds=r['scored_slots']*.001
    r.update(underlay_goodput_mbps=r['underlay_served_bits']/scored_seconds/1e6,
        overlay_goodput_mbps=r['overlay_served_bits']/scored_seconds/1e6,
        low_power_ul_goodput_mbps=r['low_power_ul_served_bits']/scored_seconds/1e6,
        contention_loss_fraction=r['contention_lost_count']/r['attempted_count'] if r['attempted_count'] else None,
        worst_vehicle_plr=max(x for x in r['per_vehicle_plr'] if x is not None),
        carry_in_packets=carry,carry_out_packets=carryout,packet_bit_ledger_max_abs_residual=float(np.abs(residual).max()),
        behavior_hashes={k:h.hexdigest() for k,h in hashes.items()},executed_action_hash=executed.hexdigest(),
        evaluation_parameters_frozen=True,frozen_parameter_hash=before,exploration_epsilon=0.,
        physical_hash=b.physical_hash(),calibration_parameter_hash=ctx['parameters']['parameter_hash'],
        wall_seconds=time.perf_counter()-started)
    return r


def compare_C3(ctx,task,result):
    path=ctx['parent']['root']/'episodes'/f'C3_combined_{task["condition_id"]}_eval{task["evaluation_seed"]}_policy{task["policy_seed"]}.json'
    old=parent.read(ctx['parent'],path);matched=[]
    for k,v in old.items():
        if isinstance(v,(int,float)) and not isinstance(v,bool) and k not in ['wall_seconds']:
            if k not in result:continue
            if not np.isclose(v,result[k],rtol=1e-10,atol=1e-10,equal_nan=True):
                raise AssertionError(f'C3 numeric replay differs: {k}')
            matched.append(k)
    if result['behavior_hashes']!=old['behavior_hashes'] or result['executed_action_hash']!=old['executed_action_hash']:
        raise AssertionError('C3 trajectory replay differs')
    result.update(C3_replayed_numeric_fields=len(matched),C3_source_file_hash=file_hash(path))


def evaluate_all(ctx,pilot=False):
    folder=ctx['root']/('pilot/episodes' if pilot else 'episodes');rows=evaluation_tasks(ctx['config'],pilot)
    agents={};durations=[];start=time.perf_counter();current=None
    train_rows={t['task_id']:t for t in training_tasks(ctx['config'],pilot)}
    for index,task in enumerate(rows):
        path=folder/f'{task["task_id"]}.json'
        if path.exists():
            r=read(ctx,path)
            if r['task']!=task or not r['evaluation_parameters_frozen']:raise ValueError('episode identity differs')
            continue
        key=(task['policy_source'],task['policy_seed'])
        if key not in agents:
            if key[0]=='D':agent=load_policy(ctx['base'],key[1])
            else:
                tt=train_rows[f'{key[0]}_p{key[1]}'];out=ctx['root']/('pilot/training' if pilot else 'training')/tt['task_id']
                trained=read(ctx,out/'result.json');original.verify_files(trained['artifacts'])
                agent=load_checkpoint(ctx,tt,trained['checkpoints'][-1])
            agents[key]=agent
        case_key=(task['condition_id'],task['evaluation_seed'])
        if current!=case_key:b,tr,margins=evaluation_case(ctx,*case_key);current=case_key
        progress(ctx,'pilot_evaluate' if pilot else 'evaluate','running',completed=index,total=len(rows),current=task['task_id'])
        r=evaluate_episode(ctx,agents[key],b,tr,margins,task['admission'])
        if key[0]=='D' and task['admission']=='power_0p2':compare_C3(ctx,task,r)
        write(ctx,path,{**r,'task':task,'development_evidence':True,'independent_confirmation':False})
        durations.append(r['wall_seconds']);log(ctx,f'{"pilot" if pilot else "formal"} eval {index+1}/{len(rows)} {task["task_id"]} {r["wall_seconds"]:.2f}s')
    return dict(episodes=len(rows),new_episode_seconds=sum(durations),elapsed_seconds=time.perf_counter()-start)


def episode_frame(ctx,pilot=False):
    records=[];vehicles=[]
    for task in evaluation_tasks(ctx['config'],pilot):
        folder=ctx['root']/('pilot/episodes' if pilot else 'episodes');r=read(ctx,folder/f'{task["task_id"]}.json')
        records.append({**task,**{k:r.get(k) for k in METRICS},
            'zero_ul_active_exposure':r['ul_active_channel_slots']==0,'bit_residual':r['packet_bit_ledger_max_abs_residual'],
            'evaluation_parameters_frozen':r['evaluation_parameters_frozen'],'wall_seconds':r['wall_seconds']})
        for v in range(10):vehicles.append({**task,'vehicle':v,'goodput_mbps':r['per_vehicle_goodput_mbps'][v],
            'plr':r['per_vehicle_plr'][v],**{k:values[v] for k,values in r['per_vehicle_counters'].items()}})
    return pd.DataFrame(records),pd.DataFrame(vehicles)


def report(ctx,pilot=False):
    base=ctx['root']/('pilot' if pilot else '');folder=base/'tables';folder.mkdir(parents=True,exist_ok=True)
    df,vehicles=episode_frame(ctx,pilot);df.to_csv(folder/'episode_metrics.csv',index=False)
    vehicles.to_csv(folder/'vehicle_metrics.csv',index=False)
    groups=['condition_id','policy_source','admission']
    summary=df.groupby(groups)[METRICS].agg(lambda x:x.mean(skipna=False)).reset_index()
    zero=df.groupby(groups).zero_ul_active_exposure.sum()
    summary['zero_ul_active_exposure_episodes']=[int(zero.loc[tuple(r[k] for k in groups)]) for _,r in summary.iterrows()]
    summary.to_csv(folder/'condition_summary.csv',index=False)
    df.groupby(groups+['policy_seed'])[METRICS].agg(lambda x:x.mean(skipna=False)).to_csv(folder/'policy_seed_summary.csv')
    paired=[]
    for cid in ctx['config']['condition_ids']:
        comparisons=[(s,'service_3200b',s,'power_0p2') for s in ['D','T_power_0p2','T_service_3200b']]
        comparisons += [('T_service_3200b',a,'T_power_0p2',a) for a in ADMISSIONS]
        comparisons += [(s,a,'D',a) for s in ['T_power_0p2','T_service_3200b'] for a in ADMISSIONS]
        for s,a,control_s,control_a in comparisons:
            x=df[(df.condition_id==cid)&(df.policy_source==s)&(df.admission==a)].set_index(['policy_seed','evaluation_seed'])
            y=df[(df.condition_id==cid)&(df.policy_source==control_s)&(df.admission==control_a)].set_index(['policy_seed','evaluation_seed'])
            for metric in METRICS:
                d=x[metric]-y[metric]
                paired.append(dict(condition_id=cid,treatment_source=s,treatment_admission=a,
                    control_source=control_s,control_admission=control_a,metric=metric,
                    mean_delta=d.mean(skipna=False),min_delta=d.min(skipna=False),max_delta=d.max(skipna=False),
                    positive_cases=int((d>1e-10).sum()),negative_cases=int((d < -1e-10).sum()),valid_cases=int(d.notna().sum())))
    pd.DataFrame(paired).to_csv(folder/'paired_changes.csv',index=False)
    lines=['# 低功率UL服务准入与匹配训练'+('：5000步pilot' if pilot else '：30000步开发实验'),'',
        '保持OL复核和冻结的校准cap；power_0p2旧门槛，service_3200b按t−1 CQI噪声受限服务代理≥3200bit准入。',
        'D为原冻结策略；另外两组从头在Reference训练，随后同样交叉评价。训练不含误差增强。',
        '所有评价使用已查看开发池，不能视为独立最终确认。pilot仅1个训练seed和1条评价trace；正式3×3也只有3个独立训练seed。','',
        '| 情境 | 策略来源 | 评价准入 | Goodput Mbps | PLR | PU访问违规 | PU活跃超限 | UL条件超限 | UL Goodput | UL发射 |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for _,r in summary.iterrows():
        risk='NA' if pd.isna(r.underlay_active_interference_rate) else f'{r.underlay_active_interference_rate*100:.3f}%'
        lines.append(f'| {r.condition_id} | {r.policy_source} | {r.admission} | {r.goodput_mbps:.2f} | {r.plr*100:.2f}% | '
            f'{r.pu_access_rate*100:.3f}% | {r.pu_active_interference_rate*100:.3f}% | {risk} | '
            f'{r.underlay_goodput_mbps:.3f} | {r.underlay_transmissions:.0f} |')
    lines+=['','3200bit是工程敏感性点；代理忽略未知当前衰落和PU→VT干扰，不保证实际服务。',
        'configured_ul_feasible_fraction仅功率诊断；admission_ul_mode_feasible_fraction才包含本轮服务准入。',
        '报告代理/实际误差、低于3200bit、零服务、UL暴露、模式替代、公平性和每seed配对差异，NA不记零。',
        'P2为已知参数的解析诊断，协调/报告零耗时；本扩展不等于原神经预测器与原控制器均已证明鲁棒。',
        '目标访问违规≤1%、PLR约16.07%；完整性通过不代表目标达到，也不代表可靠UL服务。']
    (base/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    outputs={str(p):file_hash(p) for p in [base/'report.md',*sorted(folder.glob('*.csv'))]}
    return write(ctx,base/'analysis_manifest.json',dict(passed=True,episodes=len(df),outputs=outputs,pilot=pilot,
        training_tasks=2 if pilot else 6,training_slots_per_task=5000 if pilot else 30000,independent_confirmation=False))


def verify_results(ctx,pilot=False):
    frozen=prepare(ctx);original.verify_files(frozen['prepared_files'])
    base=ctx['root']/('pilot' if pilot else '');analysis=read(ctx,base/'analysis_manifest.json');original.verify_files(analysis['outputs'])
    df,_=episode_frame(ctx,pilot);expected=len(evaluation_tasks(ctx['config'],pilot))
    if len(df)!=expected or df.task_id.nunique()!=expected or not df.evaluation_parameters_frozen.all() or df.bit_residual.max()>1e-4:
        raise AssertionError('evaluation integrity failed')
    training=[]
    for task in training_tasks(ctx['config'],pilot):
        r=read(ctx,base/'training'/task['task_id']/'result.json');original.verify_files(r['artifacts'])
        load_checkpoint(ctx,task,r['checkpoints'][-1]);training.append(r)
        if r['train_slots']!=task['slots'] or not r['update_count'] or r['initial_parameter_hash']==r['final_parameter_hash']:
            raise AssertionError('training evidence missing')
    for seed in (ctx['config']['policy_seeds'][:1] if pilot else ctx['config']['policy_seeds']):
        runs=[r for r in training if r['task']['policy_seed']==seed]
        if len({r['initial_parameter_hash'] for r in runs})!=1:raise AssertionError('paired training initial states differ')
        if [e['physical_hash'] for e in runs[0]['episodes']]!=[e['physical_hash'] for e in runs[1]['episodes']]:
            raise AssertionError('paired training physical traces differ')
    for task in evaluation_tasks(ctx['config'],pilot):
        r=read(ctx,base/'episodes'/f'{task["task_id"]}.json')
        if task['policy_source']=='D' and task['admission']=='power_0p2':compare_C3(ctx,task,r)
        if r['ul_active_channel_slots']==0 and r['underlay_active_interference_rate'] is not None:
            raise AssertionError('no UL exposure must be NA')
    observed=pd.read_csv(base/'tables/condition_summary.csv').set_index(['condition_id','policy_source','admission'])
    calculated=df.groupby(['condition_id','policy_source','admission'])[METRICS].agg(lambda x:x.mean(skipna=False))
    np.testing.assert_allclose(observed.loc[calculated.index,METRICS],calculated,rtol=1e-10,atol=1e-10,equal_nan=True)
    check(ctx)
    return write(ctx,base/'verification.json',dict(passed=True,pilot=pilot,episodes=expected,training_tasks=len(training),
        training_slots_per_task=training[0]['train_slots'],D_C3_replayed_episodes=2 if pilot else 18,
        protected_files_unchanged=len(ctx['protected']),independent_confirmation=False,
        numerical_integrity_is_not_performance_success=True))


def pilot(ctx):
    prepare(ctx);timing=[]
    for task in training_tasks(ctx['config'],True):timing.append(train_task(ctx,task,True))
    evaluated=evaluate_all(ctx,True);report(ctx,True);verified=verify_results(ctx,True)
    df,_=episode_frame(ctx,True)
    seconds_per_train_slot=sum(r['training_seconds'] for r in timing)/10000
    seconds_per_episode=float(df.wall_seconds.mean())
    result=write(ctx,ctx['root']/'pilot.json',dict(passed=True,verification_hash=verified['content_hash'],
        training_tasks=2,training_slots_per_task=5000,evaluation_episodes=12,
        training_seconds=sum(r['training_seconds'] for r in timing),evaluation=evaluated,
        forecast_training_hours=6*30000*seconds_per_train_slot/3600,
        forecast_evaluation_hours=108*seconds_per_episode/3600,
        forecast_note='pilot timing only; formal replay reaches 100000 transitions vs pilot 50000, runtime may differ',
        final_training_tasks_completed=0,no_performance_screening=True))
    progress(ctx,'pilot','completed',completed=12,total=12);return result


def train(ctx):
    prepare(ctx)
    pilot_record=read(ctx,ctx['root']/'pilot.json')
    validation=read(ctx,ctx['root']/'pilot/verification.json')
    if not pilot_record['passed'] or pilot_record['verification_hash']!=validation['content_hash']:
        raise ValueError('verified pilot required')
    original.verify_files(read(ctx,ctx['root']/'pilot/analysis_manifest.json')['outputs'])
    runs=[]
    for task in training_tasks(ctx['config']):runs.append(train_task(ctx,task))
    check(ctx)
    result=write(ctx,ctx['root']/'training_index.json',dict(training_tasks=6,runs=runs,final_step_only=True))
    progress(ctx,'train','completed',completed=6,total=6);return result


def evaluate(ctx):
    prepare(ctx);index=read(ctx,ctx['root']/'training_index.json')
    if index['training_tasks']!=6:raise ValueError('all six matched training tasks required')
    timing=evaluate_all(ctx);report(ctx);r=verify_results(ctx)
    progress(ctx,'evaluate','completed',completed=108,total=108,**timing);return r


def verify(ctx):return verify_results(ctx)
