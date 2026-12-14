"""Isolated frozen-checkpoint cost episodes, immutable attempts and preflight gate.

Only runner.episode is used. No learner/task/training entry point is dispatched.
Event time uses the original W6 pilot service budgets; host loop wall time is
not a new deployment timing measurement.
"""
import copy
from contextlib import contextmanager
from datetime import datetime, timezone
import gc
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import psutil

from . import protocol, cost_scope
from .storage_budget import episode_bound


def now(): return datetime.now(timezone.utc).isoformat()


def root_path(value):
    path=(protocol.ROOT/value).resolve()
    if path.parent!=protocol.ROOT/'tmp' or not re.fullmatch(r'r5c5_preflight_v1_cost_(?:preflight|run)(?:_[a-z0-9]+)+',path.name):
        raise ValueError('isolated cost preflight/run namespace required')
    return path


def read_plan(root):
    root=root_path(root);plan=protocol.read_json(root/'cost_run_plan.json')
    if plan['plan_hash']!=protocol.digest({k:v for k,v in plan.items() if k!='plan_hash'}):raise ValueError('cost plan changed')
    if root.as_posix()!=plan['root']:raise ValueError('cost plan moved')
    return plan


def verify_files(files):
    for name,sha in files.items():
        path=(protocol.ROOT/name).resolve()
        if not path.is_relative_to(protocol.ROOT) or protocol.file_hash(path)!=sha:raise ValueError('frozen file changed: '+name)


def manifest(folder):
    return {p.relative_to(folder).as_posix():protocol.file_hash(p) for p in folder.rglob('*') if p.is_file() and p.name!='task_manifest.json'}


def verify_manifest(folder,files):
    for name,sha in files.items():
        p=(folder/name).resolve()
        if not p.is_relative_to(folder.resolve()) or protocol.file_hash(p)!=sha:raise ValueError('attempt artifact changed: '+name)


def prepare(output, *, scope_root, preflight=False, gate=None):
    from .hardware import observe, identity
    root=root_path(output)
    if root.exists():raise ValueError('cost root already exists; resume explicitly or choose a fresh root')
    source=(protocol.ROOT/scope_root).resolve()
    if source.parent!=protocol.ROOT/'tmp' or not source.name.startswith('r5c5_preflight_v1_cost_scope_'):raise ValueError('cost scope root required')
    scope=protocol.read_json(source/'resolved_cost_scope.json')
    if scope['scope_hash']!=protocol.digest({k:v for k,v in scope.items() if k!='scope_hash'}):raise ValueError('scope identity changed')
    verify_manifest(source,protocol.read_json(source/'scope_artifact_manifest.json')['files'])
    entry=scope['config'];cost_scope.validate(entry)
    protocol._same(protocol.read_json(protocol.ROOT/cost_scope.CONFIG),entry,'active cost configuration')
    base=protocol.read_json(protocol.ROOT/entry['base_physics_and_schema_config'])
    parents={k:protocol.ROOT/v for k,v in entry['parents'].items()}
    old=protocol.read_json(parents['profiling']/'resolved_protocol.json')
    verify_files(scope['provenance']['unchanged_compute_kernels'])
    verify_files(old['protected_hashes'])
    for key in ('physics','regimes','sensing','packets','reward','mask','switching','reports','history','dqi_target',
                'freshness','messages','control_link','workers','mac','rl_common','agent_settings'):
        if base[key]!=old['entry'][key]:raise ValueError('scientific settings changed since W6: '+key)
    original=protocol.read_json(parents['profiling']/'compute_budget.json')
    old_manifest=protocol.read_json(parents['profiling']/'w6_artifact_manifest.json')
    if protocol.file_hash(parents['profiling']/'compute_budget.json')!=old_manifest['files']['compute_budget.json']:
        raise ValueError('original W6 budget changed')
    if original['budget_hash']!=protocol.digest({k:v for k,v in original.items() if k!='budget_hash'}):raise ValueError('budget identity')
    if original['protocol_hash']!=old['protocol_hash']:raise ValueError('budget protocol mismatch')
    files=dict(scope['provenance']['selected_files'])|old['protected_hashes']
    own=list((protocol.ROOT/'src/cvn_rl/experiments/r5c5_v1').glob('*.py'))
    own += [protocol.ROOT/p for p in [cost_scope.CONFIG,entry['base_physics_and_schema_config'],
        'scripts/r5c5_cost_probe_v1.py','scripts/run_r5c5_cost_probe_v1.ps1','scripts/monitor_r5c5_cost_probe_v1.ps1',
        'revision_round2/review_comments/action_plans/r5c5/design/experiment_contract.md',
        'revision_round2/review_comments/action_plans/r5c5/design/implementation_plan.md']]
    own += list(source.glob('*'))+[parents['profiling']/'compute_budget.json',parents['profiling']/'resolved_protocol.json']
    for key in ('dqi','occupancy'):
        own += [p for p in (parents[key]/'models').rglob('*') if p.is_file()]
        own.append(parents[key]/'resolved_protocol.json')
    import csv
    with (source/'checkpoint_inventory.csv').open(encoding='utf-8',newline='') as f:
        for record in csv.DictReader(f):
            weight=protocol.ROOT/record['checkpoint'];own.extend([weight,weight.parent/'policy_meta.json'])
    own.append(protocol.ROOT/entry['historical_table'])
    for path in own:files[path.relative_to(protocol.ROOT).as_posix()]=protocol.file_hash(path)
    verify_files(files)
    hardware=observe(protocol.ROOT)
    if identity(hardware)!=old['hardware_identity']:raise ValueError('hardware/software identity changed; original W6 costs need review/remeasurement')
    freeze=dict(config=entry,scope_hash=scope['scope_hash'],files=dict(sorted(files.items())),
        hardware_identity=identity(hardware),devices=old['devices'],original_budget_hash=original['budget_hash'],
        original_w6_protocol_hash=old['protocol_hash'])
    freeze['freeze_hash']=protocol.digest(freeze)
    if not preflight:
        if gate is None:raise ValueError('passed cost preflight required')
        verify_gate(gate,freeze['freeze_hash'])
    rows=[r for r in cost_scope.tasks(entry) if r['kind']=='evaluate_frozen_episode']
    if preflight:rows=[r|dict(slots=320,warmup_slots=200) for r in rows if r['seed']==entry['environment_seeds'][0]]
    base=copy.deepcopy(base);base.update(output_root=root.relative_to(protocol.ROOT).as_posix(),execution_scope='pilot')
    base['storage']['result_mode']='metrics'
    # Original budget and source identity are kept in their own fields.
    value=dict(entry=base,protocol_hash=freeze['freeze_hash'],devices=old['devices'])
    plan=dict(kind='r5c5_frozen_cost_run_v1',root=root.as_posix(),mode='preflight' if preflight else 'measurement',
        scope_root=source.relative_to(protocol.ROOT).as_posix(),freeze=freeze,value=value,tasks=rows,
        profiles={c['profiling_id']:c for c in scope['profile_cases']},budget=original,
        space_plan=scope['space_plan'],gate=str(root_path(gate)) if gate else None,
        no_training=True,created_utc=now(),signaling_window='whole episode; MAC/packet decision cohort excludes warmup')
    plan['plan_hash']=protocol.digest(plan);root.mkdir(parents=True)
    protocol.write_json(root/'cost_run_plan.json',plan,root)
    protocol.write_json(root/'hardware_observation.json',hardware,root)
    protocol.write_csv(root/'cost_tasks.csv',rows,root)
    note(root,plan,'prepared')
    return plan


def verify_gate(root,freeze_hash):
    root=root_path(root);gate=protocol.read_json(root/'cost_preflight.json')
    if gate.get('preflight_passed') is not True or gate['freeze_hash']!=freeze_hash:raise ValueError('cost preflight missing or stale')
    verify_manifest(root,gate['evidence_files'])
    return gate


def alive(record):
    try:return psutil.Process(record['pid']).is_running() and abs(psutil.Process(record['pid']).create_time()-record['process_created'])<.01
    except (KeyError,psutil.Error):return False


@contextmanager
def controller_lock(root):
    path=root/'controller.lock'
    record=dict(pid=os.getpid(),process_created=psutil.Process().create_time(),started_utc=now())
    try:
        handle=path.open('x',encoding='utf-8')
    except FileExistsError:
        old=protocol.read_json(path)
        if alive(old):raise ValueError('cost controller already active')
        path.unlink();handle=path.open('x',encoding='utf-8')
    import json
    with handle:json.dump(record,handle)
    try:yield
    finally:path.unlink(missing_ok=True)


def directory_bytes(root):return sum(p.stat().st_size for p in root.rglob('*') if p.is_file())


def check_space(root,plan,required,*,free=None,used=None):
    available=shutil.disk_usage(root).free if free is None else free
    occupied=directory_bytes(root) if used is None else used
    cap=plan['freeze']['config']['new_output_cap_bytes']
    if occupied+required>cap:raise ValueError('incremental output cap would be exceeded')
    if available<required+64*1024**2:raise ValueError('insufficient free space for next episode and 64MiB margin')
    return dict(used_bytes=occupied,free_bytes=available,next_episode_planning_bytes=required,output_cap_bytes=cap)


def completed(root,task):
    parent=root/'episodes'/task['task_id'];marker=parent/'completed.json'
    if not marker.exists():return None
    old=protocol.read_json(marker)
    if old['task_hash']!=protocol.digest(task):raise ValueError('task specification changed')
    folder=(parent/old['attempt']).resolve()
    if not folder.is_relative_to(parent.resolve()):raise ValueError('attempt path outside task')
    if protocol.file_hash(folder/'task_manifest.json')!=old['manifest_sha256']:raise ValueError('completed manifest changed')
    verify_manifest(folder,protocol.read_json(folder/'task_manifest.json')['files'])
    return folder


def note(root,plan,state,**extra):
    done=failed=0;active=[]
    for task in plan['tasks']:
        parent=root/'episodes'/task['task_id']
        if (parent/'completed.json').exists():done+=1;continue
        records=list(parent.glob('attempt_*/task.json'))
        if records:
            latest=protocol.read_json(sorted(records)[-1]);failed+=latest.get('status')=='failed'
            if latest.get('status')=='running':active.append(dict(task_id=task['task_id'],alive=alive(latest),**latest))
    value=dict(state=state,mode=plan['mode'],total=len(plan['tasks']),completed=done,failed=failed,pending=len(plan['tasks'])-done,
        active=active,updated_utc=now(),freeze_hash=plan['freeze']['freeze_hash'],new_training_tasks=0,**extra)
    protocol.write_json(root/'cost_progress.json',value,root)
    return value


def status(output):
    root=root_path(output)
    if not (root/'cost_run_plan.json').exists():return dict(state='not_started',root=str(root))
    plan=read_plan(root);value=protocol.read_json(root/'cost_progress.json')
    lock=protocol.read_json(root/'controller.lock') if (root/'controller.lock').exists() else {}
    value['controller_alive']=alive(lock);value['root']=str(root)
    if not value['controller_alive'] and value['state']=='running':value['state']='interrupted_or_worker_finishing'
    for row in value['active']:
        row['alive']=alive(row)
        if row['alive']:
            try:
                proc=psutil.Process(row['pid']);row['rss_bytes']=proc.memory_info().rss
                row['cpu_seconds']=sum(proc.cpu_times()[:2])
            except psutil.Error:pass
    return value


def worker(request_path):
    import torch
    from threadpoolctl import threadpool_limits
    from .profiling import actor_folder,dependencies,RSSProbe
    from .validation_w3 import load_dqi
    from .validation_w4 import load_occupancy
    from .local_actor import FrozenLocalActor
    from .predictors import parameter_hash
    from .runner import episode
    req=protocol.read_json(Path(request_path));root=root_path(req['root']);plan=read_plan(root)
    if req['plan_hash']!=plan['plan_hash']:raise ValueError('worker plan mismatch')
    task=req['task'];folder=(root/req['folder']).resolve()
    if not folder.is_relative_to(root/'episodes') or task not in plan['tasks']:raise ValueError('worker task mismatch')
    # Recheck the exact code/models required at worker start; controller checked all files.
    verify_files({k:v for k,v in plan['freeze']['files'].items() if not k.endswith('raw_calls.csv')})
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1,user_api='blas'):
        config=plan['freeze']['config'];entry=plan['value']['entry'];pc=plan['profiles'][task['profile_id']]
        parents={k:protocol.ROOT/v for k,v in config['parents'].items()}
        dqi=load_dqi(parents['dqi'],entry,pc['num_channels'],plan['value']['devices']['server'])
        occ=load_occupancy(parents['occupancy'],entry,plan['value']['devices']['server'])
        actor=FrozenLocalActor(entry,actor_folder(parents['actors'],pc,task['backbone']),pc['num_vehicles'],pc['num_channels'],task['backbone'],dependencies(dqi,occ))
        if any(hasattr(actor,k) for k in ('optimizer','replay','target')):raise ValueError('training state in frozen actor')
        before=parameter_hash(actor.local)
        reservoirs=(actor.win.copy(),actor.wres.copy()) if actor.esn else None
        case=dict(condition_id=task['task_id'],num_vehicles=pc['num_vehicles'],num_channels=pc['num_channels'],regime=pc['regime'],
            delivery='finite',mac=task['mode'],stack_delay_us=config['stack_delay_us'])
        calibration=plan['budget']['cases'][task['profile_id']]
        with RSSProbe(.01) as memory:
            summary=episode(plan['value'],case,actor,dqi,occ,folder,slots=task['slots'],seed=task['seed'],scored_start=task['warmup_slots'],
                decision_us=calibration['local_us'][task['backbone']],server_budgets=calibration['server_us'],
                budget_hash=plan['budget']['budget_hash'],retention_mode='metrics')
        after=parameter_hash(actor.local)
        if before!=after or actor.updates or actor.transitions or actor.targets:raise ValueError('frozen weights/training counters changed')
        if reservoirs and (not np.array_equal(reservoirs[0],actor.win) or not np.array_equal(reservoirs[1],actor.wres)):raise ValueError('reservoir weights changed')
        numeric=validate_episode(folder,root,task,plan)
        result=dict(task=task,freeze_hash=plan['freeze']['freeze_hash'],initial_parameter_hash=before,final_parameter_hash=after,
            optimizer_updates=actor.updates,transitions=actor.transitions,reservoir_weights_unchanged=True,
            actual_decisions=actor.decisions,numeric_payload_bytes=numeric,episode_bytes=directory_bytes(folder),rss=memory.result(),
            checkpoint_stage='pilot',research_evidence=False,timing_scope='modeled event time using original W6 pilot costs; not vehicle hardware timing')
        protocol.write_json(folder/'episode_result.json',result,root)


def table_data(folder,desc):
    p=(folder/desc['path']).resolve()
    if not p.is_relative_to(folder.resolve()):raise ValueError('numeric table outside episode')
    # A descriptor path is relative to its episode; base_dir is only for sample references.
    return np.fromfile(p,dtype='<i8').reshape(-1,len(desc['columns']))


def validate_episode(folder,root,task,plan):
    from .metrics import read_samples
    summary=protocol.read_json(folder/'summary.json');m=protocol.read_json(folder/'metrics_manifest.json')
    for f,h in m['files'].items():
        if protocol.file_hash(folder/'metrics'/f)!=h:raise ValueError('numeric payload changed')
    numeric=sum((folder/'metrics'/f).stat().st_size for f in m['files'])
    n=plan['profiles'][task['profile_id']]['num_vehicles'];cal=plan['budget']['cases'][task['profile_id']]
    if numeric>episode_bound(n,task['slots'])['numeric_payload_upper_bytes']:raise ValueError('numeric payload bound exceeded')
    if summary['optimizer_updates'] or summary['transitions'] or summary['scored_slots']!=task['slots']-task['warmup_slots']:
        raise ValueError('training/cohort violation')
    if not summary['packets']['bit_conservation_passed'] or not summary['packets']['packet_conservation_passed']:raise ValueError('packet accounting failed')
    mac=summary['mac']
    if mac['cohort_cycles']!=sum(mac[k] for k in ('cohort_granted','cohort_retry_drop','cohort_other_terminated','cohort_right_censored')):raise ValueError('MAC cohort accounting')
    for key in ('decision_to_access_us','request_to_access_us','retries_per_cycle'):
        ref=mac[key];values=read_samples(ref,root)
        if (values<0).any():raise ValueError('negative latency/retry')
        for q in (.5,.95):
            actual=float(np.quantile(values,q)) if len(values) else None
            if actual!=ref['statistics']['p'+str(int(q*100))]:raise ValueError('sample quantile mismatch')
    if mac['decision_to_access_us']['rows']!=mac['cohort_granted']:raise ValueError('success latency denominator')
    if task['mode']=='slotted_random_backoff' and (read_samples(mac['retries_per_cycle'],root)>4).any():raise ValueError('cycle retry limit')
    maxima=m['maximum_input_messages']
    if maxima.get('aggregation',0)>cal['maximum_profiled_aggregation_messages'] or maxima.get('cap',0)>cal['maximum_profiled_cam_messages']:
        raise ValueError('event workload exceeds measured service input envelope')
    by_worker={}
    for name,desc in m['numeric_tables'].items():
        a=table_data(folder,desc);cols={k:i for i,k in enumerate(desc['columns'])}
        if len(a)!=desc['rows']:raise ValueError('numeric row count')
        if name.startswith('worker_'):
            for row in a:
                vt=int(row[cols['vt']]);by_worker.setdefault(vt,[]).append((int(row[cols['start_us']]),int(row[cols['finish_us']])))
                if row[cols['start_us']]<row[cols['release_us']] or row[cols['finish_us']]<row[cols['start_us']]:raise ValueError('worker causality')
        elif name.startswith('receipt_') and len(a):
            if np.any(a[:,cols['available_us']]<a[:,cols['arrival_us']]) or np.any(a[:,cols['arrival_us']]<a[:,cols['source_us']]):raise ValueError('receipt causality')
        elif name in ('snapshot_dqi','snapshot_occupancy') and len(a):
            if np.any(a[:,cols['source_upper_us']]>=a[:,cols['origin_us']]):raise ValueError('future predictor source')
    for jobs in by_worker.values():
        ordered=sorted(jobs)
        if any(b[0]<a[1] for a,b in zip(ordered,ordered[1:])):raise ValueError('overlapping nonpreemptive jobs')
    return numeric


def run(output,*,resume=False):
    from .hardware import observe,identity
    root=root_path(output);plan=read_plan(root);verify_files(plan['freeze']['files'])
    if identity(observe(protocol.ROOT))!=plan['freeze']['hardware_identity']:raise ValueError('hardware/software changed since freeze')
    if plan['mode']=='measurement':verify_gate(plan['gate'],plan['freeze']['freeze_hash'])
    if not resume and (root/'episodes').exists():raise ValueError('episodes already exist; explicit --resume required')
    with controller_lock(root):
        try:
            for task in plan['tasks']:
                if completed(root,task):continue
                parent=root/'episodes'/task['task_id'];parent.mkdir(parents=True,exist_ok=True)
                for old in parent.glob('attempt_*/task.json'):
                    record=protocol.read_json(old)
                    if record['status']=='running':
                        if alive(record):raise ValueError('previous episode worker still alive')
                        protocol.write_json(old,record|dict(status='interrupted'),root)
                pc=plan['profiles'][task['profile_id']]
                bound=episode_bound(pc['num_vehicles'],task['slots'])['total_planning_upper_bytes']
                check_space(root,plan,bound)
                num=1
                while (parent/f'attempt_{num:04}').exists():num+=1
                folder=parent/f'attempt_{num:04}';folder.mkdir()
                req=dict(root=str(root),plan_hash=plan['plan_hash'],task=task,folder=folder.relative_to(root).as_posix())
                protocol.write_json(folder/'request.json',req,root)
                with (folder/'worker.log').open('x',encoding='utf-8') as log:
                    env=os.environ.copy();env['PYTHONPATH']=str(protocol.ROOT/'src')
                    proc=subprocess.Popen([sys.executable,'-m',__name__,'--worker',str(folder/'request.json')],cwd=protocol.ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                    running=dict(status='running',pid=proc.pid,process_created=psutil.Process(proc.pid).create_time(),started_utc=now(),
                        task_hash=protocol.digest(task),log=str(folder/'worker.log'))
                    protocol.write_json(folder/'task.json',running,root);note(root,plan,'running')
                    while proc.poll() is None:
                        try:check_space(root,plan,0)
                        except ValueError:
                            proc.terminate();proc.wait();raise
                        time.sleep(.5)
                if proc.returncode:raise ValueError(f'episode failed ({proc.returncode}): {folder / "worker.log"}')
                result=protocol.read_json(folder/'episode_result.json')
                if result['task']!=task or result['freeze_hash']!=plan['freeze']['freeze_hash']:raise ValueError('worker result identity')
                validate_episode(folder,root,task,plan)
                protocol.write_json(folder/'task.json',running|dict(status='completed',finished_utc=now()),root)
                protocol.write_json(folder/'task_manifest.json',dict(task_hash=protocol.digest(task),files=manifest(folder)),root)
                protocol.write_json(parent/'completed.json',dict(task_hash=protocol.digest(task),attempt=folder.name,
                    manifest_sha256=protocol.file_hash(folder/'task_manifest.json')),root)
                progress=note(root,plan,'running');print(f'cost {progress["completed"]}/{progress["total"]}: {task["task_id"]}',flush=True)
            verify_files(plan['freeze']['files']);note(root,plan,'episodes_completed')
        except BaseException as error:
            if 'proc' in locals() and proc.poll() is None:proc.terminate();proc.wait()
            if 'folder' in locals() and (folder/'task.json').exists() and not (parent/'completed.json').exists():
                protocol.write_json(folder/'task.json',protocol.read_json(folder/'task.json')|dict(status='failed',error=str(error)),root)
            note(root,plan,'failed',error=str(error));raise
    return plan


def seal_preflight(output,checks):
    root=root_path(output);plan=read_plan(root)
    if plan['mode']!='preflight' or len(plan['tasks'])!=12:raise ValueError('12 short real episodes required')
    for task in plan['tasks']:
        if completed(root,task) is None:raise ValueError('preflight episode missing')
    verify_files(plan['freeze']['files'])
    evidence={p.relative_to(root).as_posix():protocol.file_hash(p) for p in root.rglob('*') if p.is_file()
        and p.name not in {'cost_preflight.json','cost_progress.json','controller.lock'}}
    report=dict(preflight_passed=True,freeze_hash=plan['freeze']['freeze_hash'],short_frozen_episodes=12,
        complete_measurement_episodes_executed=0,training_tasks=0,checks=checks,evidence_files=evidence,
        limitations=['preflight validates execution and accounting, not scientific convergence or scalability success',
            'event time uses original W6 pilot service costs; no fresh hardware benchmark or vehicle deployment claim',
            'synchronous slotted backoff is not a full standard MAC/PHY implementation'])
    protocol.write_json(root/'cost_preflight.json',report,root);note(root,plan,'preflight_passed')
    return report


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--worker',required=True);worker(parser.parse_args().worker)
