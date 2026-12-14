"""One new mixed-distribution group, a frozen matched-budget Reference control."""
import csv
from datetime import datetime,timedelta,timezone
import hashlib
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from cvn_rl.experiments.vt_pu_service_training_v1 import engine as parent
from cvn_rl.experiments.vt_pu_service_training_v1.environment import make_env as training_env,ServiceMetrics
from cvn_rl.experiments.vt_pu_robustness_v1 import protocol as original
from cvn_rl.experiments.vt_pu_robustness_v1.guidance import FIELDS
from cvn_rl.experiments.vt_pu_robustness_v1.policies import state_hash
from cvn_rl.simulation.revision_physics import PhysicalBundle,load_bundle
from cvn_rl.simulation.revision_physics_spec import array_hash,digest,file_hash,read_json,write_json
from .data import CHANGED_ARRAYS,background_hash,paired_joint,with_shared_guidance,training_schedule
from .diagnostics import make_env,DiagnosticMetrics

ROOT=original.ROOT;DOC=original.DOC
CONFIG=ROOT/'configs/r2_r02c01_r05c03_vt_pu_augmentation_v1.json'
CONTRACT=DOC/'design/augmentation_contract_20261015.md'
METRICS=parent.METRICS


def training_tasks(c,pilot=False):
    return [dict(task_id=f'T_aug_p{s}',policy_seed=s,training_admission='service_3200b',
                 slots=c['pilot_training_slots'] if pilot else c['training_slots'])
            for s in (c['policy_seeds'][:1] if pilot else c['policy_seeds'])]


def evaluation_tasks(c,pilot=False,group=None):
    return [dict(task_id=f'{g}_{cid}_e{e}_p{s}',policy_group=g,condition_id=cid,evaluation_seed=e,policy_seed=s)
            for cid in c['condition_ids'] for e in (c['evaluation_seeds'][:1] if pilot else c['evaluation_seeds'])
            for g in ([group] if group else ['R_reference','A_augmented'])
            for s in (c['policy_seeds'][:1] if pilot else c['policy_seeds'])]


def context():
    c=read_json(CONFIG)
    if (c['version']!='vt_pu_augmentation_v1' or c['policy_seeds']!=[1,3,5]
        or c['training_trace_seeds']!=list(range(894101,894107))
        or c['evaluation_seeds']!=[860101,860113,860125]
        or c['condition_ids']!=['reference_60','joint_margin_2']
        or (c['training_slots'],c['episode_slots'],c['pilot_training_slots'],c['service_min_bits'],
            c['warmup_slots'],c['scored_slots'],c['checkpoint_every'],c['log_every'],c['device'],c['torch_threads'])
            !=(30000,5000,10000,3200,500,5000,5000,1000,'cuda',4)):
        raise ValueError('fixed matched augmentation design differs')
    for s in c['policy_seeds']:
        schedule=training_schedule(c,s)
        if len(schedule)!=6 or sum(r['condition_id']=='joint_margin_2' for r in schedule)!=3 or any(
                r['condition_id'] not in c['condition_ids'] for r in schedule):
            raise ValueError('exactly three Reference and three Joint episodes required')
        if len({r['condition_id'] for r in training_schedule(c,s,True)})!=2:
            raise ValueError('pilot prefix must contain both distributions')
    upstream=parent.context()
    verification=parent.read(upstream,upstream['root']/'verification.json')
    frozen=parent.read(upstream,upstream['root']/'protocol_frozen.json')
    analysis=parent.read(upstream,upstream['root']/'analysis_manifest.json')
    if not verification['passed'] or verification['episodes']!=108 or c['calibration_parameter_hash']!=upstream['parameters']['parameter_hash']:
        raise ValueError('verified service-training Reference control required')
    protected={**upstream['protected'],**upstream['sources'],**frozen['prepared_files'],**analysis['outputs']}
    for name in ['protocol_frozen.json','verification.json','analysis_manifest.json','training_index.json']:
        path=upstream['root']/name;protected[str(path)]=file_hash(path)
    index=parent.read(upstream,upstream['root']/'training_index.json')
    for r in index['runs']:
        protected.update(r['artifacts']);p=upstream['root']/'training'/r['task']['task_id']/'result.json'
        parent.read(upstream,p);protected[str(p)]=file_hash(p)
    for task in parent.evaluation_tasks(upstream['config']):
        p=upstream['root']/'episodes'/f'{task["task_id"]}.json'
        parent.read(upstream,p);protected[str(p)]=file_hash(p)
    sources={str(p):file_hash(p) for p in [CONFIG,CONTRACT,ROOT/'scripts/vt_pu_augmentation_v1.py',
        ROOT/'tests/test_vt_pu_augmentation_v1.py',*sorted(Path(__file__).parent.glob('*.py'))]}
    root=(ROOT/c['output_root']).resolve()
    if root!=ROOT/'results/revision_round2/r2_r02c01_r05c03_vt_pu_augmentation_v1':raise ValueError('isolated root required')
    ctx=dict(config=c,parent=upstream,base=upstream['base'],parameters=upstream['parameters'],
        root=root,sources=sources,protected=protected,
        signature=digest(dict(config=c,parent_signature=upstream['signature'],sources=sources,protected_files=protected)))
    check(ctx);return ctx


def check(ctx):
    original.verify_files(ctx['sources']);original.verify_files(ctx['protected'])
def read(ctx,path):return original.signed_read(path,ctx)
def write(ctx,path,data):return original.signed_write(path,ctx,data)
def progress(ctx,stage,status,**fields):
    write_json(ctx['root']/'progress.json',dict(stage=stage,status=status,pid=os.getpid(),signature=ctx['signature'],
        updated=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),**fields))
def log(ctx,message):
    print(message,flush=True)
    with (ctx['root']/'run.log').open('a',encoding='utf-8') as f:f.write(message+'\n')


def prepare(ctx):
    marker=ctx['root']/'protocol_frozen.json'
    if marker.exists():
        r=read(ctx,marker);original.verify_files(r['prepared_files']);check(ctx);return r
    if not read(ctx,ctx['root']/'validation.json')['passed']:raise ValueError('validate first')
    c=ctx['config'];files={};cases=[]
    condition=next(x for x in ctx['base']['config']['conditions'] if x['condition_id']=='joint_margin_2')
    for i,seed in enumerate(c['training_trace_seeds']):
        progress(ctx,'prepare','running',completed=i,total=6,current=f'joint_train{seed}')
        old_folder=ctx['parent']['root']/'data'/f'train{seed}'
        source=parent.read(ctx['parent'],old_folder/'case.json');original.verify_files(source['files'])
        reference=load_bundle(old_folder)
        folder=ctx['root']/'data'/f'joint_train{seed}';case_marker=folder/'case.json';data_path=folder/'delta.npz'
        if case_marker.exists():
            meta=read(ctx,case_marker);original.verify_files(meta['files'])
        else:
            joint,entry=paired_joint(reference,ctx['base']['formal']['entry'],condition)
            folder.mkdir(parents=True,exist_ok=True)
            tmp=folder/'delta.partial.npz';np.savez_compressed(tmp,**{k:joint.arrays[k] for k in CHANGED_ARRAYS});tmp.replace(data_path)
            meta=write(ctx,case_marker,dict(seed=seed,condition_id='joint_margin_2',entry=entry,
                spec_hash=joint.spec_hash,physical_hash=joint.physical_hash(),background_hash=background_hash(reference),
                reference_physical_hash=reference.physical_hash(),shared_guidance_hash=source['guidance_hash'],
                delta_array_hash=array_hash({k:joint.arrays[k] for k in CHANGED_ARRAYS}),
                files={str(data_path):file_hash(data_path)}))
        cases.append(meta);files.update(meta['files']);files[str(case_marker)]=file_hash(case_marker)
        log(ctx,f'prepared paired Joint {i+1}/6 seed={seed}')
    evaluation=[]
    for cid in c['condition_ids']:
        for seed in c['evaluation_seeds']:
            b,tr,margins=parent.evaluation_case(ctx['parent'],cid,seed)
            evaluation.append(dict(condition_id=cid,evaluation_seed=seed,physical_hash=b.physical_hash(),
                trace_hash=array_hash({k:v for k,v in vars(tr).items() if isinstance(v,np.ndarray)})))
    write(ctx,ctx['root']/'cases.json',dict(training=cases,evaluation=evaluation))
    for name,rows in [('training_tasks.csv',training_tasks(c)),('evaluation_tasks.csv',evaluation_tasks(c))]:
        with (ctx['root']/name).open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    for name in ['validation.json','cases.json','training_tasks.csv','evaluation_tasks.csv']:
        p=ctx['root']/name;files[str(p)]=file_hash(p)
    check(ctx)
    result=write(ctx,marker,dict(config=c,sources=ctx['sources'],protected_files=ctx['protected'],prepared_files=files,
        new_formal_training_tasks=3,reused_reference_training_tasks=3,slots_per_policy=30000,
        new_pilot_training_tasks=1,pilot_slots=10000,pilot_evaluation_episodes=4,formal_evaluation_records=36,
        reference_diagnostic_replay_episodes=18,independent_confirmation=False))
    progress(ctx,'prepare','completed',completed=6,total=6);return result


def load_case(ctx,cid,seed):
    if cid=='reference_60':return parent.load_training_case(ctx['parent'],seed)
    if cid!='joint_margin_2':raise ValueError('unknown augmentation condition')
    source_folder=ctx['parent']['root']/'data'/f'train{seed}'
    source=parent.read(ctx['parent'],source_folder/'case.json');original.verify_files(source['files'])
    reference=load_bundle(source_folder)
    folder=ctx['root']/'data'/f'joint_train{seed}';meta=read(ctx,folder/'case.json');original.verify_files(meta['files'])
    with np.load(folder/'delta.npz',allow_pickle=False) as z:delta={k:z[k] for k in z.files}
    if set(delta)!=CHANGED_ARRAYS or array_hash(delta)!=meta['delta_array_hash']:raise ValueError('Joint delta changed')
    joint=PhysicalBundle({**reference.arrays,**delta},reference.slots,reference.future_slots,seed,reference.split,meta['spec_hash'])
    if joint.physical_hash()!=meta['physical_hash'] or background_hash(joint)!=meta['background_hash']:
        raise ValueError('paired Joint background changed')
    with np.load(source_folder/'guidance.npz',allow_pickle=False) as z:guidance={k:z[k] for k in FIELDS}
    if array_hash(guidance)!=meta['shared_guidance_hash']:raise ValueError('guidance changed')
    return with_shared_guidance(joint,guidance,ctx['parameters'])


def reference_result(ctx,seed):
    return parent.read(ctx['parent'],ctx['parent']['root']/'training'/f'T_service_3200b_p{seed}'/'result.json')


def load_reference(ctx,seed,pilot=False):
    result=reference_result(ctx,seed);step=10000 if pilot else 30000
    cp=next(x for x in result['checkpoints'] if x['learning_step']==step)
    if file_hash(cp['path'])!=cp['file_sha256']:raise ValueError('Reference checkpoint changed')
    payload=torch.load(cp['path'],map_location='cpu',weights_only=False)
    if (payload['signature']!=ctx['parent']['signature'] or payload['task']!=result['task']
        or payload['learning_step']!=step or payload['input_dim']!=77
        or payload['settings']!=ctx['base']['formal']['entry']['agent_settings']
        or payload['calibration_parameter_hash']!=ctx['parameters']['parameter_hash']):
        raise ValueError('Reference prefix checkpoint provenance differs')
    agent=parent.new_agent(ctx,seed);agent._ensure_initialized(np.zeros((10,77),np.float32))
    agent.q_net.load_state_dict(payload['q_state'],strict=True);agent.target_net.load_state_dict(payload['target_state'],strict=True)
    for key in ['win','wres']:
        value=np.asarray(payload[key],np.float32)
        if value.shape!=getattr(agent,key).shape or not np.isfinite(value).all():raise ValueError('invalid ESN array')
        setattr(agent,key,value.copy())
    agent.set_eval_mode(True);agent.q_net.eval();agent.target_net.eval();agent.reset_episode()
    if state_hash(agent)!=cp['frozen_parameter_hash'] or state_hash(agent)!=payload['frozen_parameter_hash']:
        raise ValueError('Reference parameter hash differs')
    return agent


def train_task(ctx,task,pilot=False):
    out=ctx['root']/('pilot/training' if pilot else 'training')/task['task_id'];marker=out/'result.json'
    if marker.exists():
        r=read(ctx,marker);original.verify_files(r['artifacts'])
        if r['task']!=task:raise ValueError('training identity differs')
        return r
    out.mkdir(parents=True,exist_ok=True);af=out/'attempts.json';attempts=read_json(af) if af.exists() else []
    attempt=len(attempts)+1;work=out/f'attempt{attempt}';work.mkdir()
    attempts.append(dict(attempt=attempt,restart_from_step=0,started=datetime.now().isoformat()));write_json(af,attempts)
    agent=parent.new_agent(ctx,task['policy_seed'],True);agent.set_eval_mode(False)
    c=ctx['config'];started=time.perf_counter();episodes=[];checkpoints=[];initial=None;block=ServiceMetrics()
    paths=[work/'updates.csv',work/'behavior.csv']
    with paths[0].open('w',encoding='utf-8',newline='') as uf,paths[1].open('w',encoding='utf-8',newline='') as bf:
        uw=bw=None
        for item in training_schedule(c,task['policy_seed'],pilot):
            b,tr,margins=load_case(ctx,item['condition_id'],item['seed'])
            env=training_env(ctx['base'],tr,b,ctx['parameters'],margins,'service_3200b',3200.,0)
            obs,infos=env.reset();agent.reset_episode();agent._ensure_initialized(obs)
            if np.any(agent.reservoir_states):raise AssertionError('ESN did not reset')
            if initial is None:
                initial=state_hash(agent)
                if initial!=reference_result(ctx,task['policy_seed'])['initial_parameter_hash']:
                    raise AssertionError('matched initial network/ESN differs')
            for local in range(b.slots):
                backlog=np.array([bool(q) for q in env.queues]);actions=agent.select_actions(obs,infos)
                nxt,reward,done,record=env.step(actions);ni=env.agent_infos();agent.last_update=None
                agent.observe_batch(obs,actions,reward,nxt,done,infos,ni)
                block.add(env,obs,infos,actions,reward,record,backlog);obs,infos=nxt,ni
                if agent.last_update is not None:
                    if uw is None:uw=csv.DictWriter(uf,fieldnames=list(agent.last_update));uw.writeheader()
                    uw.writerow(agent.last_update)
                step=agent.env_steps
                if step%c['log_every']==0:
                    row=dict(learning_step=step,episode=item['episode'],condition_id=item['condition_id'],
                        update_count=agent.update_count,**{k:v for k,v in block.metrics().items() if isinstance(v,(int,float)) or v is None})
                    if bw is None:bw=csv.DictWriter(bf,fieldnames=list(row));bw.writeheader()
                    bw.writerow(row);uf.flush();bf.flush();block=ServiceMetrics()
                    progress(ctx,'pilot_train' if pilot else 'train','running',current=task['task_id'],
                        learning_step=step,total_slots=task['slots'],condition_id=item['condition_id'])
                    log(ctx,f'{"pilot" if pilot else "formal"} {task["task_id"]} {step}/{task["slots"]} {item["condition_id"]}')
                if step%c['checkpoint_every']==0:
                    checkpoints.append(parent.save_checkpoint(ctx,agent,task,work/f'step{step:05}.pt'))
            if not done:raise AssertionError('training episode must terminate')
            episodes.append(dict(**item,slots=b.slots,physical_hash=b.physical_hash(),
                shared_background_hash=background_hash(b),terminal=True,terminal_unfinished_packets=sum(len(q) for q in env.queues),
                unfinished_counted_as_overflow=False))
    if agent.env_steps!=task['slots'] or not agent.update_count or initial==state_hash(agent):raise AssertionError('training failed')
    artifacts={str(p):file_hash(p) for p in paths};artifacts.update({p['path']:p['file_sha256'] for p in checkpoints})
    result=dict(task=task,train_slots=agent.env_steps,initial_parameter_hash=initial,final_parameter_hash=state_hash(agent),
        update_count=agent.update_count,training_seconds=time.perf_counter()-started,episodes=episodes,checkpoints=checkpoints,
        artifacts=artifacts,pilot=pilot,attempt=attempt,reference_training_reused=True)
    loaded=parent.load_checkpoint(ctx,task,checkpoints[-1])
    if state_hash(loaded)!=result['final_parameter_hash'] or loaded.env_steps or len(loaded.replay):
        raise AssertionError('checkpoint reload failed')
    agent.close();return write(ctx,marker,result)


def evaluate_episode(ctx,agent,b,tr,margins):
    started=time.perf_counter();warmup=500
    env=make_env(ctx['base'],tr,b,ctx['parameters'],margins,warmup)
    obs,infos=env.reset();agent.reset_episode();agent.set_eval_mode(True);before=state_hash(agent);counter=DiagnosticMetrics()
    hashes={k:hashlib.sha256() for k in ['actions','service','queue','reward','observations','masks']};executed=hashlib.sha256()
    for t in range(b.slots):
        if t==warmup:
            carry=sum(sum(p[1]<warmup for p in q) for q in env.queues)
            carrybits=np.array([sum(p[0] for p in q if p[1]<warmup) for q in env.queues])
        backlog=np.array([bool(q) for q in env.queues]);actions=agent.select_actions(obs,infos)
        nxt,reward,_,record=env.step(actions)
        for key,value in dict(actions=actions,service=record['served_bits'],queue=record['queue_lengths'],reward=reward,
                observations=obs,masks=np.stack([i['action_mask'] for i in infos])).items():
            hashes[key].update(np.ascontiguousarray(value).tobytes())
        executed.update(np.ascontiguousarray(record['executed_actions']).tobytes())
        if t>=warmup:counter.add(env,obs,infos,actions,reward,record,backlog)
        obs,infos=nxt,env.agent_infos()
    r=counter.metrics();carryout=sum(len(q) for q in env.queues)
    if r['generated_packets']+carry!=r['dropped_packets']+r['completed_packets']+carryout:raise AssertionError('packet ledger imbalance')
    pending=np.array([sum(p[0] for p in q) for q in env.queues]);v=counter.vehicle
    residual=v['arrivals']*32000+carrybits-v['drops']*32000-v['served_bits']-pending
    np.testing.assert_allclose(residual,0,rtol=0,atol=1e-4)
    if state_hash(agent)!=before or agent.env_steps or len(agent.replay):raise AssertionError('evaluation learned')
    if r['ol_reviewed_transmissions']!=r['overlay_transmissions'] or r['review_report_count']<=0:raise AssertionError('OL review inactive')
    if r['selected_ol_mean_busy_posterior'] is not None and r['selected_ol_mean_busy_posterior']>.005+1e-12:
        raise AssertionError('OL gate bypassed')
    seconds=r['scored_slots']*.001
    r.update(underlay_goodput_mbps=r['underlay_served_bits']/seconds/1e6,
        overlay_goodput_mbps=r['overlay_served_bits']/seconds/1e6,low_power_ul_goodput_mbps=r['low_power_ul_served_bits']/seconds/1e6,
        contention_loss_fraction=r['contention_lost_count']/r['attempted_count'] if r['attempted_count'] else None,
        worst_vehicle_plr=max(x for x in r['per_vehicle_plr'] if x is not None),carry_in_packets=carry,carry_out_packets=carryout,
        packet_bit_ledger_max_abs_residual=float(np.abs(residual).max()),evaluation_parameters_frozen=True,
        frozen_parameter_hash=before,exploration_epsilon=0.,physical_hash=b.physical_hash(),
        calibration_parameter_hash=ctx['parameters']['parameter_hash'],behavior_hashes={k:h.hexdigest() for k,h in hashes.items()},
        executed_action_hash=executed.hexdigest(),wall_seconds=time.perf_counter()-started)
    return r


def compare_reference(ctx,task,result):
    path=ctx['parent']['root']/'episodes'/f'T_service_3200b_service_3200b_{task["condition_id"]}_e{task["evaluation_seed"]}_p{task["policy_seed"]}.json'
    old=parent.read(ctx['parent'],path);matched=0
    for k,v in old.items():
        if k in result and isinstance(v,(int,float)) and not isinstance(v,bool) and k!='wall_seconds':
            if not np.isclose(v,result[k],rtol=1e-10,atol=1e-10,equal_nan=True):raise AssertionError(f'Reference replay differs: {k}')
            matched+=1
    if old['behavior_hashes']!=result['behavior_hashes'] or old['executed_action_hash']!=result['executed_action_hash']:
        raise AssertionError('passive diagnosis changed Reference trajectory')
    result.update(reference_replayed_numeric_fields=matched,reference_source_file_hash=file_hash(path))


def evaluate_all(ctx,pilot=False,group=None):
    rows=evaluation_tasks(ctx['config'],pilot,group);folder=ctx['root']/('pilot/episodes' if pilot else 'episodes');agents={};current=None
    trained={t['policy_seed']:t for t in training_tasks(ctx['config'],pilot)};durations=[]
    for index,task in enumerate(rows):
        path=folder/f'{task["task_id"]}.json'
        if path.exists():
            old=read(ctx,path)
            if old['task']!=task:raise ValueError('completed episode identity differs')
            continue
        key=(task['policy_group'],task['policy_seed'])
        if key not in agents:
            if key[0]=='R_reference':agent=load_reference(ctx,key[1],pilot)
            else:
                t=trained[key[1]];out=ctx['root']/('pilot/training' if pilot else 'training')/t['task_id']
                r=read(ctx,out/'result.json');original.verify_files(r['artifacts']);agent=parent.load_checkpoint(ctx,t,r['checkpoints'][-1])
            agents[key]=agent
        case_key=(task['condition_id'],task['evaluation_seed'])
        if current!=case_key:b,tr,margins=parent.evaluation_case(ctx['parent'],*case_key);current=case_key
        progress(ctx,'pilot_evaluate' if pilot else ('diagnose' if group else 'evaluate'),'running',completed=index,total=len(rows),current=task['task_id'])
        r=evaluate_episode(ctx,agents[key],b,tr,margins)
        if task['policy_group']=='R_reference' and not pilot:compare_reference(ctx,task,r)
        write(ctx,path,{**r,'task':task,'development_evidence':True,'independent_confirmation':False,
                       'policy_training_slots':10000 if pilot else 30000})
        durations.append(r['wall_seconds']);log(ctx,f'{"pilot" if pilot else "formal"} eval {index+1}/{len(rows)} {task["task_id"]} {r["wall_seconds"]:.2f}s')
    return dict(episodes=len(rows),new_episode_seconds=sum(durations))


def frames(ctx,pilot=False,group=None):
    records=[];vehicles=[];folder=ctx['root']/('pilot/episodes' if pilot else 'episodes')
    for task in evaluation_tasks(ctx['config'],pilot,group):
        r=read(ctx,folder/f'{task["task_id"]}.json')
        records.append({**task,**{k:r.get(k) for k in METRICS},'wall_seconds':r['wall_seconds'],
                        'zero_UL_exposure':r['ul_active_channel_slots']==0})
        for v in range(10):
            row={**task,'vehicle':v,'goodput_mbps':r['per_vehicle_goodput_mbps'][v],'plr':r['per_vehicle_plr'][v]}
            row.update({k:values[v] for k,values in r['per_vehicle_counters'].items()})
            row.update({k:values[v] for k,values in r['passive_vehicle_counters'].items()})
            row.update(mean_bs_distance_m=row['distance_to_bs_sum_m']/5000,
                mean_bits_per_grant=row['served_bits']/row['grants'] if row['grants'] else None,
                oracle_service_gap_bits=row['oracle_best_bits']-row['served_bits'])
            vehicles.append(row)
    return pd.DataFrame(records),pd.DataFrame(vehicles)


def diagnostic_report(ctx):
    df,v=frames(ctx,group='R_reference');folder=ctx['root']/'diagnostics';folder.mkdir(exist_ok=True)
    v.to_csv(folder/'vehicle_metrics.csv',index=False)
    numeric=[k for k in v.select_dtypes(include='number').columns if k not in ['vehicle','evaluation_seed','policy_seed']]
    v.groupby(['condition_id','vehicle'])[numeric].mean().to_csv(folder/'vehicle_means.csv')
    worst=[]
    for _,g in v.groupby(['condition_id','evaluation_seed','policy_seed']):
        row=g.sort_values('drops',ascending=False).iloc[0].to_dict();worst.append(row)
    w=pd.DataFrame(worst);w.to_csv(folder/'worst_vehicle_per_episode.csv',index=False)
    lines=['# 冻结Reference策略困难车辆被动诊断','',
        '18个完整episode重放上轮T_service/service_3200b，所有共同指标/轨迹须一致。当前真值只用于动作执行后的诊断。',
        '单车oracle忽略车辆间信道互斥，机会差不是可消除丢包，不能相加视为可部署系统吞吐。','',
        '| 情境 | 最差车辆平均PLR | 获准平均bit/次 | 非空时无动作比例 | 非空时主动闲置比例 | 非空时争用失败比例 |',
        '|---|---:|---:|---:|---:|---:|']
    for cid,g in w.groupby('condition_id'):
        lines.append(f'| {cid} | {g.plr.mean()*100:.2f}% | {g.mean_bits_per_grant.mean():.0f} | '
            f'{(g.no_feasible_slots/g.backlogged_slots).mean()*100:.2f}% | '
            f'{(g.voluntary_idle_slots/g.backlogged_slots).mean()*100:.2f}% | '
            f'{(g.contention_lost_slots/g.backlogged_slots).mean()*100:.2f}% |')
    lines+=['','完整逐车数据包含满队列、OL/UL实际服务、候选可用性、距离及三类事后机会差。',
        '争用失败车辆保留队列，PLR仍为溢出丢包/到包；争用率不能直接当作PLR。']
    (folder/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return write(ctx,ctx['root']/'diagnostic_complete.json',dict(passed=True,episodes=18,
        outputs={str(p):file_hash(p) for p in sorted(folder.iterdir()) if p.is_file()},passive_only=True))


def diagnose(ctx):
    prepare(ctx);evaluate_all(ctx,group='R_reference');r=diagnostic_report(ctx);check(ctx)
    progress(ctx,'diagnose','completed',completed=18,total=18);return r


def report(ctx,pilot=False):
    df,v=frames(ctx,pilot);base=ctx['root']/('pilot' if pilot else '');folder=base/'tables';folder.mkdir(parents=True,exist_ok=True)
    df.to_csv(folder/'episode_metrics.csv',index=False);v.to_csv(folder/'vehicle_metrics.csv',index=False)
    keys=['condition_id','policy_group'];summary=df.groupby(keys)[METRICS].agg(lambda x:x.mean(skipna=False)).reset_index()
    summary.to_csv(folder/'condition_summary.csv',index=False)
    df.groupby(keys+['policy_seed'])[METRICS].agg(lambda x:x.mean(skipna=False)).to_csv(folder/'policy_seed_summary.csv')
    paired=[]
    for cid in ctx['config']['condition_ids']:
        a=df[(df.condition_id==cid)&(df.policy_group=='A_augmented')].set_index(['policy_seed','evaluation_seed'])
        b=df[(df.condition_id==cid)&(df.policy_group=='R_reference')].set_index(['policy_seed','evaluation_seed'])
        for metric in METRICS:
            delta=a[metric]-b[metric]
            paired.append(dict(condition_id=cid,metric=metric,mean_delta=delta.mean(skipna=False),min_delta=delta.min(skipna=False),
                max_delta=delta.max(skipna=False),positive_cases=int((delta>1e-10).sum()),negative_cases=int((delta < -1e-10).sum()),valid_cases=int(delta.notna().sum())))
    pd.DataFrame(paired).to_csv(folder/'paired_changes.csv',index=False)
    lines=['# 同预算误差增强训练'+('：10000步pilot' if pilot else '：30000步开发对照'),' ',
        'R_reference复用同预算Reference训练checkpoint；A_augmented从同seed初始化在Reference/Joint各半训练。',
        '保护/准入/架构/奖励/仲裁保持不变；评价均为已查看开发池，未独立确认。',
        'pilot用10000步Reference前缀checkpoint；正式用最终30000步。三训练seed×三trace不是九个独立训练重复。','',
        '| 情境 | 训练组 | Goodput Mbps | PLR | PU访问违规 | PU活跃超限 | UL条件超限 | UL Goodput |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for _,r in summary.iterrows():
        risk='NA' if pd.isna(r.underlay_active_interference_rate) else f'{r.underlay_active_interference_rate*100:.3f}%'
        lines.append(f'| {r.condition_id} | {r.policy_group} | {r.goodput_mbps:.3f} | {r.plr*100:.3f}% | '
            f'{r.pu_access_rate*100:.3f}% | {r.pu_active_interference_rate*100:.3f}% | {risk} | {r.underlay_goodput_mbps:.3f} |')
    lines+=['','没有根据开发结果选checkpoint、调cap或剔除失败组；NA不等于零风险。',
        '逐车当前真值机会差只作事后诊断，不是可实现服务保证；原P2/零协调开销等限制保留。',
        '目标访问≤1%、PLR约16.07%；完整性通过不等于性能达标。']
    (base/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return write(ctx,base/'analysis_manifest.json',dict(passed=True,episodes=len(df),pilot=pilot,
        outputs={str(p):file_hash(p) for p in [base/'report.md',*sorted(folder.glob('*.csv'))]},independent_confirmation=False))


def verify_results(ctx,pilot=False):
    frozen=prepare(ctx);original.verify_files(frozen['prepared_files']);base=ctx['root']/('pilot' if pilot else '')
    analysis=read(ctx,base/'analysis_manifest.json');original.verify_files(analysis['outputs']);rows=evaluation_tasks(ctx['config'],pilot)
    for task in rows:
        r=read(ctx,base/'episodes'/f'{task["task_id"]}.json')
        if r['task']!=task or not r['evaluation_parameters_frozen'] or r['packet_bit_ledger_max_abs_residual']>1e-4 or r['passive_gap_ledger_max_abs_residual']>1e-3:
            raise AssertionError('evaluation integrity differs')
        if r['ul_active_channel_slots']==0 and r['underlay_active_interference_rate'] is not None:raise AssertionError('zero exposure must be NA')
        if task['policy_group']=='R_reference' and not pilot:compare_reference(ctx,task,r)
    for task in training_tasks(ctx['config'],pilot):
        r=read(ctx,base/'training'/task['task_id']/'result.json');original.verify_files(r['artifacts'])
        parent.load_checkpoint(ctx,task,r['checkpoints'][-1])
        if r['train_slots']!=task['slots'] or r['episodes'][-1]['episode']!=(1 if pilot else 5):raise AssertionError('budget differs')
        if r['initial_parameter_hash']!=reference_result(ctx,task['policy_seed'])['initial_parameter_hash']:raise AssertionError('initial states differ')
        conditions=[x['condition_id'] for x in r['episodes']]
        if conditions.count('joint_margin_2')!=(1 if pilot else 3):raise AssertionError('mixture differs')
    df,_=frames(ctx,pilot);calc=df.groupby(['condition_id','policy_group'])[METRICS].agg(lambda x:x.mean(skipna=False))
    observed=pd.read_csv(base/'tables/condition_summary.csv').set_index(['condition_id','policy_group'])
    np.testing.assert_allclose(calc,observed.loc[calc.index,METRICS],rtol=1e-10,atol=1e-10,equal_nan=True)
    check(ctx)
    return write(ctx,base/'verification.json',dict(passed=True,pilot=pilot,episodes=len(rows),
        new_training_tasks=1 if pilot else 3,reused_reference_training_tasks=1 if pilot else 3,
        matched_slots_per_policy=10000 if pilot else 30000,protected_files_unchanged=len(ctx['protected']),
        independent_confirmation=False,numerical_integrity_is_not_performance_success=True))


def pilot(ctx):
    prepare(ctx);r=train_task(ctx,training_tasks(ctx['config'],True)[0],True)
    timing=evaluate_all(ctx,True);report(ctx,True);v=verify_results(ctx,True)
    df,_=frames(ctx,True)
    result=write(ctx,ctx['root']/'pilot.json',dict(passed=True,verification_hash=v['content_hash'],
        new_training_tasks=1,matched_slots_per_policy=10000,new_reference_training_tasks=0,evaluation_episodes=4,
        training_seconds=r['training_seconds'],evaluation=timing,new_formal_tasks_completed=0,
        forecast_new_training_hours=r['training_seconds']/10000*90000/3600,
        forecast_new_evaluation_hours=float(df.wall_seconds.mean())*18/3600,
        no_performance_screening=True))
    progress(ctx,'pilot','completed',completed=4,total=4);return result


def train(ctx):
    prepare(ctx);p=read(ctx,ctx['root']/'pilot.json');v=read(ctx,ctx['root']/'pilot/verification.json')
    if not p['passed'] or p['verification_hash']!=v['content_hash']:raise ValueError('verified pilot required')
    original.verify_files(read(ctx,ctx['root']/'pilot/analysis_manifest.json')['outputs'])
    runs=[train_task(ctx,t) for t in training_tasks(ctx['config'])];check(ctx)
    result=write(ctx,ctx['root']/'training_index.json',dict(new_training_tasks=3,runs=runs,reference_retrained=0))
    progress(ctx,'train','completed',completed=3,total=3);return result


def evaluate(ctx):
    prepare(ctx);r=read(ctx,ctx['root']/'training_index.json')
    if r['new_training_tasks']!=3:raise ValueError('all three augmented strategies required')
    diagnose(ctx);timing=evaluate_all(ctx);report(ctx);v=verify_results(ctx)
    progress(ctx,'evaluate','completed',completed=36,total=36,**timing);return v


def verify(ctx):return verify_results(ctx)
