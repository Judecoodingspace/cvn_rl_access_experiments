from pathlib import Path
import csv
import os
import time
import numpy as np
import torch
from cvn_rl.experiments.r5c2_training_diagnostics.engine import new_agent,state_hash,load_checkpoint as legacy_load
from cvn_rl.experiments.r5c2_training_diagnostics.data import load_trace as legacy_trace
from .protocol import (read_json,write_json,file_hash,digest,signed_read,signed_write,
                       observation_identity,verify,verify_files,progress)
from .data import load_trace
from .environment import UtilityEnv,UtilityBehavior,field_slices


def save_checkpoint(ctx,task,agent,path):
    payload=dict(q_state=agent.q_net.state_dict(),target_state=agent.target_net.state_dict(),
        win=agent.win,wres=agent.wres,settings=ctx['formal']['entry']['agent_settings'],
        input_dim=agent.input_dim,task=task,learning_step=agent.env_steps,
        signature=ctx['prepared']['signature'],observation_hash=observation_identity(ctx,task['group']),
        cqi_reference_mbps=ctx['prepared']['references']['raw_link_q95'],frozen_parameter_hash=state_hash(agent))
    path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix('.partial.pt')
    torch.save(payload,tmp); tmp.replace(path)
    return dict(path=str(path),file_sha256=file_hash(path),learning_step=agent.env_steps,
                frozen_parameter_hash=payload['frozen_parameter_hash'])


def load_agent(ctx,task,checkpoint=None):
    if task['group'] in ('P','F'):
        r=next(x for x in ctx['prepared']['reused_policies'] if x['group']==task['group'] and x['policy_seed']==task['policy_seed'])
        payload=torch.load(r['checkpoint']['path'],map_location='cpu',weights_only=False)
        if payload['learning_step']!=30000 or payload['input_dim']!=field_slices()[1]:raise ValueError('reused checkpoint step/dimension mismatch')
        return legacy_load(ctx['diagnosis'],r['old_task'],r['checkpoint']['path'],r['checkpoint']['file_sha256'])
    if checkpoint is None:
        r=signed_read(ctx['root']/'training'/task['task_id']/'result.json',ctx['prepared']['signature'])
        verify_files(r['artifacts']); checkpoint=r['checkpoints'][-1]
        if r['train_slots']!=30000 or checkpoint['learning_step']!=30000: raise ValueError('final formal checkpoint required')
    if file_hash(checkpoint['path'])!=checkpoint['file_sha256']: raise ValueError('new checkpoint hash changed')
    x=torch.load(checkpoint['path'],map_location='cpu',weights_only=False)
    if x['learning_step']!=checkpoint['learning_step']:raise ValueError('checkpoint step mismatch')
    if (x['signature']!=ctx['prepared']['signature'] or x['task']!=task
        or x['observation_hash']!=observation_identity(ctx,task['group'])
        or x['settings']!=ctx['formal']['entry']['agent_settings']
        or x['cqi_reference_mbps']!=ctx['prepared']['references']['raw_link_q95']
        or x['input_dim']!=field_slices()[1]): raise ValueError('new checkpoint interface mismatch')
    agent=new_agent(ctx,task['policy_seed'])
    agent._ensure_initialized(np.zeros((10,x['input_dim']),np.float32))
    agent.q_net.load_state_dict(x['q_state']); agent.target_net.load_state_dict(x['target_state'])
    agent.win=np.asarray(x['win'],np.float32).copy(); agent.wres=np.asarray(x['wres'],np.float32).copy()
    agent.set_eval_mode(True); agent.q_net.eval(); agent.target_net.eval()
    if state_hash(agent)!=x['frozen_parameter_hash']: raise ValueError('new checkpoint weights changed')
    return agent


def evaluate_episode(ctx,task,agent,item,loaded=None):
    start=time.perf_counter(); warm=ctx['config']['evaluation_warmup_slots']
    b,tr=loaded if loaded is not None else load_trace(item,task['group'])
    if b.slots!=warm+ctx['config']['evaluation_scored_slots'] or b.future_slots: raise ValueError('scored episode/tail boundary mismatch')
    env=UtilityEnv(tr,ctx['formal']['entry'],b,task['group'],ctx['prepared']['references']['raw_link_q95'],warm)
    obs,infos=env.reset(); agent.reset_episode(); agent.set_eval_mode(True)
    before=state_hash(agent); rng=digest(agent.rng.bit_generator.state); behavior=UtilityBehavior(); carry=0
    for t in range(b.slots):
        if t==warm: carry=sum(sum(pkt[1]<warm for pkt in q) for q in env.queues)
        backlog=np.array([bool(q) for q in env.queues]); actions=agent.select_actions(obs,infos)
        nxt,reward,_,record=env.step(actions)
        if t>=warm: behavior.add(env,obs,infos,actions,reward,record,backlog)
        obs,infos=nxt,env.agent_infos()
    result=behavior.metrics(); carryout=sum(len(q) for q in env.queues)
    if result['generated_packets']+carry!=result['dropped_packets']+result['completed_packets']+carryout:
        raise AssertionError('packet ledger failed')
    if state_hash(agent)!=before or digest(agent.rng.bit_generator.state)!=rng or agent.env_steps or len(agent.replay):
        raise AssertionError('evaluation performed learning or altered parameters/RNG')
    return dict(**result,carry_in_packets=carry,carry_out_packets=carryout,
        unfinished_scored_arrivals=result['generated_packets']-result['dropped_packets']-result['completed_scored_arrivals'],
        frozen_parameter_hash=before,evaluation_parameters_frozen=True,physical_hash=b.physical_hash(),
        wall_seconds=time.perf_counter()-start)


def preflight(ctx):
    verify(ctx,True); signature=ctx['prepared']['signature']; files={}; legacy={}; count=0
    item=next(x for x in ctx['diagnosis']['prepared']['traces'] if x['trace_id']=='E600100')
    for task in [t for t in ctx['tasks'] if t['group'] in ('P','F')]:
        agent=load_agent(ctx,task); loaded=legacy_trace(item,task['group']=='P')
        metrics=evaluate_episode(ctx,task,agent,item,loaded)
        system='B00' if task['group']=='P' else 'C00'
        path=ctx['diagnosis']['root']/'evaluation'/f'D_{system}_p{task["policy_seed"]}_x1'/'test_seen_step30000_E600100.json'
        expected=read_json(path); legacy[str(path)]=file_hash(path)
        for k in ('goodput_mbps','per_vt_goodput_mbps','plr','served_bits','generated_packets','dropped_packets',
                  'completed_packets','carry_in_packets','carry_out_packets','pu_interference_rate','mean_reward',
                  'action_counts','forced_no_access','voluntary_no_access'):
            np.testing.assert_allclose(metrics[k],expected[k],rtol=1e-8,atol=1e-8,err_msg=f'{task["task_id"]}/{k}')
        dst=ctx['root']/'preflight'/f'{task["task_id"]}.json'
        signed_write(dst,dict(signature=signature,task=task,passed=True,metrics=metrics,legacy_reference=str(path)))
        files[str(dst)]=file_hash(dst);count+=1
        progress(ctx,'preflight','running',completed=count,total=10,current=task['task_id'])
        print(f'preflight {count}/10 {task["task_id"]}',flush=True)
    verify(ctx,True)
    result=signed_write(ctx['root']/'preflight.json',dict(signature=signature,passed=True,reproduced_policies=count,
        case_hashes=files,legacy_inputs=legacy))
    progress(ctx,'preflight','completed',completed=10,total=10);return result


def training_task(ctx,task,pilot=False):
    if task['group'] not in ('N','O'): raise ValueError('only N/O require new training')
    total=5000 if pilot else ctx['config']['train_slots']; start=time.perf_counter()
    out=ctx['root']/('pilot/training' if pilot else 'training')/task['task_id'];marker=out/'result.json'
    sig=ctx['prepared']['signature']
    if marker.exists():
        r=signed_read(marker,sig)
        if r['task']!=task or r['train_slots']!=total: raise ValueError('training task mismatch')
        verify_files(r['artifacts']);return r
    out.mkdir(parents=True,exist_ok=True)
    agent=new_agent(ctx,task['policy_seed'],instrument=True);agent.set_eval_mode(False)
    cps=[];episodes=[];maxima=dict(td_loss=0.,q_abs_max=0.,target_abs_max=0.,gradient_norm_before_clip=0.)
    updatefile=out/'updates.csv'; logfile=out/'behavior.csv';block=UtilityBehavior()
    with updatefile.open('w',newline='',encoding='utf-8') as uf,logfile.open('w',newline='',encoding='utf-8') as lf:
        uw=lw=None
        for ep,item in enumerate(x for x in ctx['prepared']['traces'] if x['kind']=='train'):
            b,tr=load_trace(item,task['group']);env=UtilityEnv(tr,ctx['formal']['entry'],b,task['group'],ctx['prepared']['references']['raw_link_q95'])
            obs,infos=env.reset();agent.reset_episode();agent._ensure_initialized(obs)
            if np.any(agent.reservoir_states): raise AssertionError('ESN memory not reset')
            before_step=agent.env_steps
            for local in range(min(b.slots,total-agent.env_steps)):
                backlog=np.array([bool(q) for q in env.queues]);acts=agent.select_actions(obs,infos)
                nxt,rew,done,record=env.step(acts);ni=env.agent_infos();agent.last_update=None
                agent.observe_batch(obs,acts,rew,nxt,done,infos,ni)
                block.add(env,obs,infos,acts,rew,record,backlog);obs,infos=nxt,ni
                if agent.last_update is not None:
                    if not all(np.isfinite(v) for v in agent.last_update.values()): raise AssertionError('nonfinite learning update')
                    for k in maxima: maxima[k]=max(maxima[k],float(agent.last_update[k]))
                    if uw is None:uw=csv.DictWriter(uf,fieldnames=list(agent.last_update));uw.writeheader()
                    uw.writerow(agent.last_update)
                step=agent.env_steps
                if step%ctx['config']['log_every']==0 or step==total:
                    row=dict(learning_step=step,episode=ep,local_slot=local+1,update_count=agent.update_count,
                        epsilon=float(agent._epsilon()),**{k:v for k,v in block.metrics().items() if isinstance(v,(int,float))})
                    if lw is None:lw=csv.DictWriter(lf,fieldnames=list(row));lw.writeheader()
                    lw.writerow(row);lf.flush();uf.flush();block=UtilityBehavior()
                    progress(ctx,'pilot' if pilot else 'train','running',current=task['task_id'],learning_step=step,
                        total_slots=total,current_task_seconds=time.perf_counter()-start)
                    write_json(out/'progress.json',dict(task=task,status='running',learning_step=step,total_slots=total,pid=os.getpid()))
                    print(f'{"pilot" if pilot else "train"} {task["task_id"]} {step}/{total} slots',flush=True)
                if step%ctx['config']['checkpoint_every']==0:
                    cps.append(save_checkpoint(ctx,task,agent,out/f'checkpoints/step_{step:05}.pt'))
                if step==total:break
            episodes.append(dict(seed=item['seed'],slots=agent.env_steps-before_step,physical_hash=item['prefix_hash'],
                terminal_unfinished_packets=sum(len(q) for q in env.queues),unfinished_is_drop=False))
            if agent.env_steps==total:break
    if agent.env_steps!=total or agent.update_count<=0:raise AssertionError('training budget/update gate failed')
    verify(ctx);artifacts={str(f):file_hash(f) for f in (updatefile,logfile)}
    artifacts.update({cp['path']:cp['file_sha256'] for cp in cps})
    result=signed_write(marker,dict(signature=sig,task=task,train_slots=total,checkpoints=cps,artifacts=artifacts,
        episodes=episodes,update_count=agent.update_count,update_maxima=maxima,finite_updates=True,
        final_parameter_hash=state_hash(agent),training_seconds=time.perf_counter()-start,pilot=pilot))
    agent.close();write_json(out/'progress.json',dict(status='completed',learning_step=total,total_slots=total,task=task))
    return result


def pilot(ctx):
    sig=ctx['prepared']['signature'];pre=signed_read(ctx['root']/'preflight.json',sig)
    if not pre['passed']:raise ValueError('preflight gate missing')
    item=next(x for x in ctx['prepared']['traces'] if x['kind']=='pilot_validation');rows=[]
    for group in ('N','O'):
        task=next(t for t in ctx['tasks'] if t['group']==group and t['policy_seed']==1)
        run=training_task(ctx,task,True);agent=load_agent(ctx,task,run['checkpoints'][-1])
        ep=evaluate_episode(ctx,task,agent,item)
        rows.append(dict(task_id=task['task_id'],training_seconds=run['training_seconds'],
            evaluation_seconds=ep['wall_seconds'],updates=run['update_count'],metrics=ep))
    forecast=dict(training_hours=10*30000*np.mean([r['training_seconds']/5000 for r in rows])/3600,
        evaluation_hours=500*np.mean([r['evaluation_seconds'] for r in rows])/3600)
    forecast['total_hours']=forecast['training_hours']+forecast['evaluation_hours']
    result=signed_write(ctx['root']/'pilot.json',dict(signature=sig,passed=True,tasks=rows,forecast=forecast,
        selection='fixed N_s1/O_s1; old validation only; no goodput screening',formal_test_evaluated=False))
    progress(ctx,'pilot','completed',completed=2,total=2);return result


def freeze(ctx):
    sig=ctx['prepared']['signature'];pre=signed_read(ctx['root']/'preflight.json',sig);pil=signed_read(ctx['root']/'pilot.json',sig)
    tests=read_json(ctx['root']/'validation.json')
    if not pre['passed'] or pre['reproduced_policies']!=10 or not pil['passed'] or not tests['passed'] or tests['source_hashes']!=ctx['sources']:
        raise ValueError('behavior/preflight/pilot gates incomplete or stale')
    verify(ctx,True);verify_files(pre['case_hashes']);verify_files(pre['legacy_inputs'])
    for r in pil['tasks']:
        run=signed_read(ctx['root']/'pilot/training'/r['task_id']/'result.json',sig);verify_files(run['artifacts'])
    gates={str(ctx['root']/n):file_hash(ctx['root']/n) for n in ('prepared.json','validation.json','preflight.json','pilot.json')}
    path=ctx['root']/'utility_frozen.json'
    if path.exists():
        existing=read_json(path)
        if existing['signature']!=sig or existing['gate_files']!=gates:raise ValueError('never overwrite an existing different freeze')
        return existing
    result=dict(signature=sig,gate_files=gates,expected_new_training_tasks=10,expected_reused_policies=10,
        expected_formal_episodes=500,final_checkpoint=30000,formal_training_started=False,forecast=pil['forecast'])
    write_json(path,result);progress(ctx,'freeze','completed',training_tasks=10,evaluation_episodes=500);return result


def train(ctx):
    verify(ctx,True);rows=[t for t in ctx['tasks'] if t['group'] in ('N','O')]
    for i,task in enumerate(rows):
        training_task(ctx,task);print(f'completed training {i+1}/10 {task["task_id"]}',flush=True)
    progress(ctx,'train','completed',completed=10,total=10);return dict(completed=10)


def evaluate(ctx):
    verify(ctx,True);sig=ctx['prepared']['signature'];count=0
    policies={}
    for task in ctx['tasks']:
        if task['group'] in ('P','F'):
            r=next(x for x in ctx['prepared']['reused_policies'] if x['group']==task['group'] and x['policy_seed']==task['policy_seed'])
            cp=r['checkpoint']
        else:
            r=signed_read(ctx['root']/'training'/task['task_id']/'result.json',sig)
            if r['task']!=task or r['train_slots']!=30000 or len(r['checkpoints'])!=6:raise ValueError('all ten complete N/O runs required before formal evaluation')
            verify_files(r['artifacts']);cp=r['checkpoints'][-1]
        if cp['learning_step']!=30000 or file_hash(cp['path'])!=cp['file_sha256']:raise ValueError('final checkpoint changed')
        policies[task['task_id']]=cp['file_sha256']
    for task in ctx['tasks']:
        agent=load_agent(ctx,task);out=ctx['root']/'evaluation'/task['task_id'];files={}
        parameter_hash=state_hash(agent)
        for item in [r for r in ctx['prepared']['traces'] if r['kind']=='test']:
            path=out/f'{task["task_id"]}_eval{item["seed"]}.json'
            if path.exists():
                row=signed_read(path,sig)
                if (row['task']!=task or row['eval_seed']!=item['seed'] or row['observation_hash']!=observation_identity(ctx,task['group'])
                    or row['policy_sha256']!=policies[task['task_id']] or row['frozen_parameter_hash']!=parameter_hash):
                    raise ValueError('evaluation case identity changed')
            else:
                ep=evaluate_episode(ctx,task,agent,item)
                row=signed_write(path,dict(**ep,signature=sig,task=task,eval_seed=item['seed'],
                    observation_hash=observation_identity(ctx,task['group']),guidance_hash=item['guidance_hash'],
                    policy_sha256=policies[task['task_id']]))
            files[str(path)]=file_hash(path);count+=1
            progress(ctx,'evaluate','running',current=f'{task["task_id"]}/{item["seed"]}',completed=count,total=500)
            print(f'evaluate {count}/500 {task["task_id"]} trace {item["seed"]}',flush=True)
        verify(ctx)
        signed_write(out/'result.json',dict(signature=sig,task=task,episodes=25,artifacts=files))
    progress(ctx,'evaluate','completed',completed=count,total=500);return dict(episodes=count)
