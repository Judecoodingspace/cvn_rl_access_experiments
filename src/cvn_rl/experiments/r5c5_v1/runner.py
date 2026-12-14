"""Pilot episode loop; task-level attempts/resume, not slot-level continuation."""
import gc
import time
import os
from datetime import datetime,timezone
import torch
from . import protocol
from .data import _inside,_validate_manifest
from .predictors import parameter_hash
from .physics_stream import physical_entry,StreamingPhysics
from .guidance import GuidanceEngine
from .environment import Environment
from .ledger import LedgerStore,attach
from .agent_adapter import AgentAdapter


def episode(value,case,actor,dqi,occupancy,folder,*,slots,seed,scored_start=0,decision_us=300,server_budgets=None,budget_hash=None,retention_mode=None,verify_trajectory=False):
    root=protocol.output_root(value['entry']);folder=_inside(folder,root)
    mode=retention_mode or value['entry']['storage']['result_mode']
    if mode=='metrics':
        from .metrics import MetricsStore
        store=MetricsStore(folder,root,start_us=scored_start*1000,end_us=slots*1000,verify_trajectory=verify_trajectory)
    elif mode=='full_debug':store=LedgerStore(folder/'ledger.sqlite',verify_trajectory=verify_trajectory)
    else:raise ValueError('unknown retention mode')
    actor.audit=store.journal('replay_transitions') if mode=='full_debug' or verify_trajectory else None
    stream=StreamingPhysics(physical_entry(value['entry'],case['num_channels'],case['regime']),
                            seed,slots,case['num_vehicles'],'test' if actor.eval_mode else 'train',0,256)
    budgets=server_budgets or dict(aggregation=80,cap=100,dqi=300,occupancy=150,rx=30)
    setup_start=time.perf_counter();env=None;loop_start=None
    try:
        for chunk in stream:
            for i in range(chunk.slots):
                row={k:a[i] for k,a in chunk.arrays.items()}
                if env is None:
                    g=GuidanceEngine(value['entry'],row['position_m'],row['velocity_m_s'],stream.pu,dqi,occupancy,budgets,
                        ideal=case['delivery']=='ideal',stack_delay_us=case.get('stack_delay_us',0),
                        budget_kind='measured_pilot_p95' if budget_hash else 'diagnostic_not_measured')
                    env=Environment(g,actor,decision_us,mac_mode=case['mac'],seed=seed,
                        r_ref=dqi.meta['preprocessing']['r_ref_mbps'])
                    attach(store,env);loop_start=time.perf_counter()
                env.step(row,chunk.start_slot+i)
                store.flush(env.clock.now_us)
        env.finish();actor.finish_episode();store.flush(env.clock.now_us)
        if actor.core.device.type=='cuda':torch.cuda.synchronize(actor.core.device)
        loop_end=time.perf_counter()
        summary=env.summary(scored_start*1000)
        summary.update(level='W5_pilot_only',actor=actor.name,rl_train_loop_wall_seconds=loop_end-loop_start if not actor.eval_mode else None,
            held_out_eval_wall_seconds=loop_end-loop_start if actor.eval_mode else None,
            episode_setup_wall_seconds=loop_start-setup_start,summary_wall_seconds=time.perf_counter()-loop_end,
            physical_seed=seed,rl_seed=actor.seed,transitions=actor.transitions,optimizer_updates=actor.updates,
            target_copies=actor.targets,actual_decisions=actor.decisions,reservoir_updates=actor.reservoir_updates.tolist(),
            train_device=str(actor.core.device),local_device='cpu',diagnostic_host_torch_threads=torch.get_num_threads(),
            inference_budget_measured=bool(budget_hash),compute_budget_hash=budget_hash,server_budgets_us=budgets,retention_mode=mode)
        if mode=='full_debug':assert all(s['settled'] for s in env.slots)
        assert actor.episode_slots==slots
        assert not actor.esn or int(actor.reservoir_updates.sum())==actor.decisions
        if not actor.eval_mode:assert actor.transitions==slots*case['num_vehicles']
        summary['ledger']=store.seal(env.clock.now_us)
        protocol.write_json(folder/'summary.json',summary,root)
        return summary
    finally:
        store.abort();actor.audit=None


def task(value,case,name,dqi,occupancy,*,resume=False,with_eval=True):
    entry=value['entry'];root=protocol.output_root(entry)
    if entry['execution_scope']!='pilot':raise ValueError('formal RL disabled before W7')
    cid=case['condition_id'];seed=1;budget=entry['pilot_budget']
    dependencies=dict(dqi_weights=dqi.meta['weights_sha256'],dqi_preprocessing=dqi.meta['preprocessing']['hash'],
        occupancy_weights=occupancy.meta['weights_sha256'],r_ref_mbps=dqi.meta['preprocessing']['r_ref_mbps'])
    spec=dict(protocol_hash=value['protocol_hash'],case=case,agent=name,seed=seed,dependencies=dependencies,
              train_slots=budget['rl_train_slots'],with_eval=with_eval,eval_budget=budget,
              train_physics_seed=500000+100*seed,eval_physics_seed=entry['rl_budget']['eval_seed_base']+100*seed)
    task_hash=protocol.digest(spec)
    parent=root/'pilot_actors'/f'{cid}_{name}_seed{seed}'
    marker=parent/'completed.json'
    if resume and marker.exists():
        old=protocol.read_json(marker)
        if old['task_hash']!=task_hash:raise ValueError('completed pilot task identity mismatch')
        folder=_inside(parent/old['attempt'],root)
        manifest=protocol.read_json(folder/'task_manifest.json')
        if protocol.file_hash(folder/'task_manifest.json')!=old['manifest_sha256']:raise ValueError('completed manifest changed')
        _validate_manifest(folder,manifest)
        actor=AgentAdapter(entry,name,case['num_vehicles'],case['num_channels'],seed,training_device=value['devices']['training'],eval_mode=True)
        actor.load(folder/'policy',dependencies=dependencies)
        return protocol.read_json(folder/'result.json')|dict(resumed=True)
    number=1
    while (parent/f'attempt_{number:04}').exists():number+=1
    import psutil
    for previous in parent.glob('attempt_*/task.json'):
        record=protocol.read_json(previous)
        if record.get('status')=='running':
            pid=record.get('pid')
            if type(pid) is int and pid>0 and psutil.pid_exists(pid):raise ValueError('pilot task already has a live process')
            protocol.write_json(previous,record|dict(status='interrupted'),root)
    folder=_inside(parent/f'attempt_{number:04}',root)
    folder.mkdir(parents=True,exist_ok=False)
    protocol.write_json(folder/'task.json',dict(status='running',task_hash=task_hash,spec=spec,pid=os.getpid(),
        started_utc=datetime.now(timezone.utc).isoformat()),root)
    try:
        actor=AgentAdapter(entry,name,case['num_vehicles'],case['num_channels'],seed,training_device=value['devices']['training'])
        initial=parameter_hash(actor.local)
        training=episode(value,case,actor,dqi,occupancy,folder/'train',slots=budget['rl_train_slots'],seed=spec['train_physics_seed'])
        assert actor.updates>0 and parameter_hash(actor.local)!=initial
        checkpoint_start=time.perf_counter()
        meta=actor.save(folder/'policy',dependencies=dependencies,root=root)
        checkpoint_seconds=time.perf_counter()-checkpoint_start
        del actor;gc.collect()
        evaluations=[]
        if with_eval:
            for index in range(budget['eval_episodes']):
                actor=AgentAdapter(entry,name,case['num_vehicles'],case['num_channels'],seed,
                    training_device=value['devices']['training'],eval_mode=True)
                actor.load(folder/'policy',dependencies=dependencies)
                before=parameter_hash(actor.local)
                evaluation=episode(value,case,actor,dqi,occupancy,folder/f'eval_{index:02}',
                    slots=budget['warmup_slots']+budget['scored_slots'],
                    seed=spec['eval_physics_seed']+index,scored_start=budget['warmup_slots'])
                assert actor.transitions==actor.updates==0 and parameter_hash(actor.local)==before
                evaluations.append(evaluation);del actor;gc.collect()
        result=dict(case_id=cid,agent=name,seed=seed,attempt=folder.relative_to(root).as_posix(),
            task_hash=task_hash,policy_meta_sha256=protocol.file_hash(folder/'policy/policy_meta.json'),
            training=training,evaluations=evaluations,checkpoint_io_wall_seconds=checkpoint_seconds,
            preflight_passed=False,research_evidence=False,resumed=False)
        protocol.write_json(folder/'result.json',result,root)
        protocol.write_json(folder/'task.json',dict(status='completed',task_hash=task_hash,spec=spec),root)
        files={p.relative_to(folder).as_posix():protocol.file_hash(p) for p in folder.rglob('*') if p.is_file()}
        protocol.write_json(folder/'task_manifest.json',dict(task_hash=task_hash,files=files),root)
        protocol.write_json(marker,dict(task_hash=task_hash,attempt=folder.name,
            manifest_sha256=protocol.file_hash(folder/'task_manifest.json')),root)
        print(f'W5 {cid} {name}: slots={training["slots"]} transitions={training["transitions"]} updates={training["optimizer_updates"]} evals={len(evaluations)}',flush=True)
        return result
    except Exception as error:
        protocol.write_json(folder/'task.json',dict(status='failed',task_hash=task_hash,spec=spec,error=str(error)),root)
        raise
