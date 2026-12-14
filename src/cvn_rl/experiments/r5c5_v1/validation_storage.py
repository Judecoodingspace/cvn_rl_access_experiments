"""W7 storage subgate: paired real-model episodes and isolated growth probes."""
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import numpy as np
from . import protocol
from .metrics import read_samples
from .storage_budget import formal_bound,episode_bound

SCIENCE_KEYS=('actor','budget_kind','decision_budget_us','schema','slots','scored_slots','packets','mac',
    'decisions','cohort_decisions','cpu_busy_slots','deadline_miss','cancellations','no_access_reason_counts',
    'per_vt_served_bits','jain_fairness','transmissions','pu_access_violations','pu_access_violation_rate',
    'busy_channel_slots','pu_interference_violations','pu_interference_violation_rate','guidance')


def equivalent(a,b,root,path='summary'):
    if isinstance(b,dict) and b.get('kind')=='r5c5_numeric_i64_v1':
        values=read_samples(b,root);np.testing.assert_array_equal(a,values,err_msg=path)
        if len(values):
            assert b['statistics']['p50']==float(np.quantile(values,.5)),path
            assert b['statistics']['p95']==float(np.quantile(values,.95)),path
        return
    if isinstance(a,dict):
        assert set(a)==set(b),path
        for key in a:equivalent(a[key],b[key],root,path+'.'+key)
    elif isinstance(a,list):
        assert len(a)==len(b),path
        for i,(x,y) in enumerate(zip(a,b)):equivalent(x,y,root,path+f'[{i}]')
    elif isinstance(a,float):assert math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-6),(path,a,b)
    else:assert a==b,(path,a,b)


def worker(request_file):
    import torch
    from threadpoolctl import threadpool_limits
    from .validation_w3 import load_dqi
    from .validation_w4 import load_occupancy,parent_root
    from .profiling import actor_folder,dependencies,RSSProbe
    from .local_actor import FrozenLocalActor
    from .agent_adapter import AgentAdapter
    from .predictors import parameter_hash
    from .runner import episode
    req=protocol.read_json(request_file);root=Path(req['root']);value=protocol.read_json(root/'resolved_protocol.json')
    if req['protocol_hash']!=value['protocol_hash']:raise ValueError('storage worker identity')
    protocol.verify_protected(value['source_hashes'])
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1,user_api='blas'):
        entry=value['entry'];case=req['case'];profile=req['profile_case'];name=req['agent']
        dqi=load_dqi(parent_root(req['dqi_root']),entry,case['num_channels'],value['devices']['server'])
        occ=load_occupancy(req['occupancy_root'],entry,value['devices']['server'])
        folder=actor_folder(parent_root(req['actor_root']),profile,name);deps=dependencies(dqi,occ)
        if req['training']:
            actor=AgentAdapter(entry,name,case['num_vehicles'],case['num_channels'],1,training_device='cpu')
            actor.load(folder,dependencies=deps)
        else:actor=FrozenLocalActor(entry,folder,case['num_vehicles'],case['num_channels'],name,deps)
        before=parameter_hash(actor.local)
        c=req['calibration'];out=Path(req['folder'])
        with RSSProbe(.01) as memory:
            summary=episode(value,case,actor,dqi,occ,out,slots=req['slots'],seed=req['seed'],scored_start=req['scored_start'],
                decision_us=req.get('decision_us',c['local_us'][name]),server_budgets=c['server_us'],
                budget_hash=req['budget_hash'],retention_mode=req['mode'],verify_trajectory=req['verify_trajectory'])
        after=parameter_hash(actor.local)
        if req['training']:assert actor.updates>0 and before!=after
        else:assert actor.updates==actor.transitions==0 and before==after
        result=dict(summary='summary.json',request_hash=protocol.digest(req),initial_parameter_hash=before,final_parameter_hash=after,
            rss=memory.result(),mode=req['mode'],slots=req['slots'],n=case['num_vehicles'],agent=name,
            numeric_payload_upper_bytes=episode_bound(case['num_vehicles'],req['slots'])['numeric_payload_upper_bytes'],
            episode_bytes=sum(p.stat().st_size for p in out.rglob('*') if p.is_file()),
            memory_scope='isolated single episode; frozen predictors/actor or short CPU learner, chunked physics and actual unbounded control backlog',
            timing_scope='storage validation CPU1; includes optional paired-validation hashes, not a new inference benchmark')
        if req['mode']=='metrics':
            manifest=protocol.read_json(out/'metrics_manifest.json')
            numeric=sum((out/'metrics'/name).stat().st_size for name in manifest['files'])
            assert numeric<=result['numeric_payload_upper_bytes']
            for name,sha in manifest['files'].items():assert protocol.file_hash(out/'metrics'/name)==sha
            result['numeric_payload_bytes']=numeric
        protocol.write_json(out/'storage_result.json',result,root)


def check(value,*,dqi_root,occupancy_root,actor_root,budget_root):
    from .validation_w4 import parent_root
    root=protocol.output_root(value['entry'])
    if value['entry']['execution_scope']!='pilot':raise ValueError('storage checks require isolated pilot scope')
    if (root/'storage_progress.json').exists() or (root/'episodes').exists():raise ValueError('storage attempt already exists; use a fresh root')
    parents=[parent_root(p) for p in (dqi_root,occupancy_root,actor_root,budget_root)]
    old_value=protocol.read_json(parents[3]/'resolved_protocol.json');old_budget=protocol.read_json(parents[3]/'compute_budget.json')
    artifact=protocol.read_json(parents[3]/'w6_artifact_manifest.json')
    assert all(protocol.file_hash(parents[3]/p)==sha for p,sha in artifact['files'].items())
    assert old_budget['budget_hash']==protocol.digest({k:v for k,v in old_budget.items() if k!='budget_hash'})
    kernels=['workloads','state','local_actor','predictors','guidance','messages','workers','clock','mac','packets','history','physics_stream']
    unchanged={}
    for kernel in kernels:
        name=f'src/cvn_rl/experiments/r5c5_v1/{kernel}.py'
        if protocol.file_hash(protocol.ROOT/name)!=old_value['source_hashes'][name]:raise ValueError('W6 compute kernel changed; explicit recalibration required')
        unchanged[name]=old_value['source_hashes'][name]
    protocol.write_json(root/'read_only_w6_budget_reference.json',dict(original_protocol_hash=old_value['protocol_hash'],
        original_budget_hash=old_budget['budget_hash'],formal_use_allowed=False,unchanged_compute_kernels=unchanged,
        note='Original pilot budget provenance preserved; this storage check does not re-sign W6 or freeze formal execution'),root)
    guarded={p:protocol.file_hash(p) for parent in parents for p in parent.rglob('*') if p.is_file()}
    profiles={c['profiling_id']:c for c in protocol.profile_cases(value['entry'])}
    episodes=[];pairs=[];growth=[];progress=0;started=time.perf_counter()

    def run(tag,case,pid,name,mode,*,slots=320,score=200,training=False,verify=True,decision_us=None):
        folder=root/'episodes'/tag
        request=dict(root=str(root),folder=str(folder),protocol_hash=value['protocol_hash'],case=case,profile_case=profiles[pid],
            agent=name,mode=mode,slots=slots,scored_start=score,training=training,verify_trajectory=verify,
            seed=500100 if training else 600123,dqi_root=str(parents[0]),occupancy_root=str(parents[1]),actor_root=str(parents[2]),
            calibration=old_budget['cases'][pid],budget_hash=old_budget['budget_hash'])
        if decision_us is not None:request['decision_us']=decision_us
        req=root/'requests'/f'{tag}.json';protocol.write_json(req,request,root)
        log=root/'worker_logs'/f'{tag}.log';log.parent.mkdir(parents=True,exist_ok=True)
        env=os.environ.copy();env['PYTHONPATH']=str(protocol.ROOT/'src')
        with log.open('w',encoding='utf-8') as handle:
            proc=subprocess.Popen([sys.executable,'-m',__name__,'--worker',str(req)],env=env,cwd=protocol.ROOT,stdout=handle,stderr=subprocess.STDOUT)
            protocol.write_json(root/'storage_active.json',dict(pid=proc.pid,tag=tag),root)
            code=proc.wait()
        if code:raise ValueError(f'storage worker failed ({code}): {log}')
        result=protocol.read_json(folder/'storage_result.json');assert result['request_hash']==protocol.digest(request)
        episodes.append(result|dict(tag=tag,case=case,folder=str(folder.relative_to(root))))
        return protocol.read_json(folder/'summary.json'),result

    def note(latest):
        nonlocal progress
        progress+=1
        protocol.write_json(root/'storage_progress.json',dict(completed=progress,total=15,latest=latest,
            preflight_passed=False,research_evidence=False),root)
        print(f'storage {progress}/15: {latest}',flush=True)

    checks=[('S04','P07','priority_winner',0),('S06','P07','slotted_random_backoff',0),
            ('P05_finite','P05','slotted_random_backoff',0),('S06_stack10000','P07','slotted_random_backoff',10000)]
    for cid,pid,mac,stack in checks:
        pc=profiles[pid];case=dict(condition_id=cid,num_vehicles=pc['num_vehicles'],num_channels=pc['num_channels'],regime=pc['regime'],
            delivery='finite',mac=mac,stack_delay_us=stack)
        for ai,name in enumerate(protocol.AGENTS):
            tag=f'{cid}_{ai}'
            full,fr=run(tag+'_f',case,pid,name,'full_debug')
            compact,mr=run(tag+'_m',case,pid,name,'metrics')
            equivalent({k:full[k] for k in SCIENCE_KEYS},{k:compact[k] for k in SCIENCE_KEYS},root)
            assert full['ledger']['verification_digests']==compact['ledger']['verification_digests']
            assert fr['final_parameter_hash']==mr['final_parameter_hash']
            original=None
            if stack==0:
                old=protocol.read_json(parents[3]/'calibrated_checks'/f'{cid}_{name}'/'summary.json')
                equivalent({k:old[k] for k in SCIENCE_KEYS},{k:full[k] for k in SCIENCE_KEYS},root)
                original=True
            pairs.append(dict(case_id=cid,agent=name,training=False,original_w6_science_identical=original,
                full_bytes=fr['episode_bytes'],metrics_bytes=mr['episode_bytes'],reduction_factor=fr['episode_bytes']/mr['episode_bytes'],
                counters_samples_p50_p95_equal=True,trajectory_hashes_equal=True))
            note(tag)
    # Real training feedback and parameter-update equivalence, not only frozen actors.
    pc=profiles['P07'];case=dict(condition_id='train_S06',num_vehicles=30,num_channels=30,regime='competitive',
        delivery='finite',mac='slotted_random_backoff',stack_delay_us=0)
    for ai,name in enumerate(protocol.AGENTS):
        full,fr=run(f'train{ai}_f',case,'P07',name,'full_debug',score=0,training=True)
        compact,mr=run(f'train{ai}_m',case,'P07',name,'metrics',score=0,training=True)
        equivalent({k:full[k] for k in SCIENCE_KEYS},{k:compact[k] for k in SCIENCE_KEYS},root)
        assert full['ledger']['verification_digests']==compact['ledger']['verification_digests']
        assert fr['final_parameter_hash']==mr['final_parameter_hash']
        pairs.append(dict(case_id='train_S06',agent=name,training=True,full_bytes=fr['episode_bytes'],metrics_bytes=mr['episode_bytes'],
            reduction_factor=fr['episode_bytes']/mr['episode_bytes'],counters_samples_p50_p95_equal=True,trajectory_hashes_equal=True,
            optimizer_updates=full['optimizer_updates'],final_parameter_hash_equal=True))
        note(f'train{ai}')
    # Busy/deadline isolation uses the same case and both storage modes.
    name=protocol.AGENTS[0]
    full,fr=run('deadline_f',case,'P07',name,'full_debug',decision_us=1200)
    compact,mr=run('deadline_m',case,'P07',name,'metrics',decision_us=1200)
    equivalent({k:full[k] for k in SCIENCE_KEYS},{k:compact[k] for k in SCIENCE_KEYS},root)
    assert compact['deadline_miss']>0 and full['ledger']['verification_digests']==compact['ledger']['verification_digests']
    pairs.append(dict(case_id='deadline',agent=name,training=False,full_bytes=fr['episode_bytes'],metrics_bytes=mr['episode_bytes'],
        reduction_factor=fr['episode_bytes']/mr['episode_bytes'],counters_samples_p50_p95_equal=True,trajectory_hashes_equal=True))
    note('deadline')
    pc=profiles['P05'];case=dict(condition_id='growth_P05',num_vehicles=50,num_channels=40,regime='competitive',
        delivery='finite',mac='slotted_random_backoff',stack_delay_us=10000)
    for ai,name in enumerate(protocol.AGENTS):
        for slots in (1000,4000):
            summary,result=run(f'growth{ai}_{slots}',case,'P05',name,'metrics',slots=slots,score=200,
                verify=False)
            growth.append(result|dict(vt_slots=50*slots,bytes_per_vt_slot=result['episode_bytes']/(50*slots),
                peak_live_records=summary['ledger']['peak_live_records'],control_link=summary['guidance']['control_link']))
            note(f'growth{ai}_{slots}')
    assert progress==15
    bound=formal_bound(value['entry']);old_density=protocol.read_json(parents[3]/'resource_budget.json')
    observed=max(r['episode_bytes']/(r['n']*r['slots']) for r in episodes if r['mode']=='metrics')
    upper=bound['all_episode_planning_upper_bytes'];restart_allowance=math.ceil(upper*.20)
    dataset=math.ceil(value['resource_estimates']['all_dataset_array_lower_bound_bytes']*1.25)
    models=2*1024**3;reserve=value['entry']['storage']['disk_reserve_bytes'];free=shutil.disk_usage(protocol.ROOT).free
    required=upper+restart_allowance+dataset+models+reserve
    resources=dict(method='schema release-count ceiling plus explicit planning allowances; observed density is a separate cross-check',
        **bound,observed_metrics_max_bytes_per_vt_slot=observed,
        observed_metrics_projection_bytes=math.ceil(observed*bound['formal_vt_slots']),
        old_raw_sqlite_projection_bytes=old_density['projected_raw_sqlite_bytes_at_mean'],
        restart_allowance_bytes=restart_allowance,dataset_with_25pct_allowance_bytes=dataset,model_checkpoint_allowance_bytes=models,
        disk_reserve_bytes=reserve,current_free_bytes=free,total_required_planning_bytes=required,
        storage_capacity_planning_passed=free>=required,
        limits=['20% failed-attempt allowance is a planning limit, not a bound on arbitrary repeated failures',
            '2MiB/episode metadata and 2GiB checkpoint allowances must remain enforced by later controller checks',
            'unlimited debug retention is excluded; existing artifacts are already excluded from current free space',
            'capacity subgate does not prove control FIFO stability or complete W7 preflight'])
    protocol.write_json(root/'metrics_storage_budget.json',resources,root)
    assert all(protocol.file_hash(p)==sha for p,sha in guarded.items())
    protocol.verify_protected(value['protected_hashes']);protocol.verify_protected(value['source_hashes'])
    result=dict(level='W7_storage_subgate_only',storage_mode_checks_passed=True,preflight_passed=False,research_evidence=False,
        protocol_hash=value['protocol_hash'],formal_training_started=False,experiment_matrix_unchanged=True,
        paired_checks=pairs,growth=growth,episodes=episodes,resources=resources,parent_files_unchanged=len(guarded),
        old_w6_budget_reused_only_for_validation=True,elapsed_seconds=time.perf_counter()-started,
        limitations=['No formal training launched; W7 controller/freeze/monitor/resume and forecast-age/backlog analysis remain',
            'Old W6 inference measurements are preserved with original identity; no formal compute budget re-signed',
            'Paired runs include verification hashes; growth runs disable those hashes and historical replay auditing'])
    protocol.write_json(root/'storage_validation.json',result,root)
    protocol.write_json(root/'storage_artifact_manifest.json',dict(protocol_hash=value['protocol_hash'],
        files={p.relative_to(root).as_posix():protocol.file_hash(p) for p in root.rglob('*') if p.is_file() and p.name!='storage_artifact_manifest.json'}),root)
    return result


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--worker',required=True);worker(parser.parse_args().worker)
