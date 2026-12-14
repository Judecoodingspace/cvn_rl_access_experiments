"""Measured-budget event checks and explicitly scoped resource projections."""
import gc
from pathlib import Path
import shutil
import numpy as np
import torch
from . import protocol
from .profiling import actor_folder, dependencies, RSSProbe
from .validation_w3 import load_dqi,quantiles
from .validation_w4 import load_occupancy
from .local_actor import FrozenLocalActor
from .runner import episode


def integration(value,budget,parents):
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(1)
    root=protocol.output_root(value['entry']);results=[]
    with threadpool_limits(limits=1,user_api='blas'):
        occ=load_occupancy(parents[1],value['entry'],value['devices']['server'])
        profiles=protocol.profile_cases(value['entry'])
        for cid,pid,mac in (('S04','P07','priority_winner'),('S06','P07','slotted_random_backoff'),
                             ('P05_finite','P05','slotted_random_backoff')):
            case=next(row for row in profiles if row['profiling_id']==pid)
            calibrated=budget['cases'][pid]
            dqi=load_dqi(parents[0],value['entry'],case['num_channels'],value['devices']['server'])
            for name in protocol.AGENTS:
                actor=FrozenLocalActor(value['entry'],actor_folder(parents[2],case,name),
                    case['num_vehicles'],case['num_channels'],name,dependencies(dqi,occ))
                folder=root/'calibrated_checks'/f'{cid}_{name}'
                if folder.exists(): raise ValueError('calibrated integration overwrite forbidden; use a fresh root')
                before=actor.meta['parameter_hash']
                actual=dict(condition_id=cid,num_vehicles=case['num_vehicles'],num_channels=case['num_channels'],
                    regime=case['regime'],delivery='finite',mac=mac,stack_delay_us=0)
                with RSSProbe(.01) as probe:
                    summary=episode(value,actual,actor,dqi,occ,folder,slots=320,seed=600123,scored_start=200,
                        decision_us=calibrated['local_us'][name],server_budgets=calibrated['server_us'],budget_hash=budget['budget_hash'],retention_mode='full_debug')
                from .predictors import parameter_hash
                assert parameter_hash(actor.local)==before and actor.updates==actor.transitions==0
                assert summary['inference_budget_measured'] and summary['compute_budget_hash']==budget['budget_hash']
                import sqlite3,json
                db=sqlite3.connect(folder/'ledger.sqlite')
                def rows(journal):
                    return (json.loads(row[0]) for row in db.execute('SELECT payload FROM records WHERE journal=? ORDER BY ordinal',(journal,)))
                maxima={'aggregation':0,'cap':0}
                for row in rows('server_snapshots'):
                    component=row['component']
                    if component in maxima: maxima[component]=max(maxima[component],row['input_messages'])
                    if component in ('dqi','occupancy'): assert row['source_upper_us']<row['origin_us']
                for journal in ['worker_server']+[f'worker_vt{v}' for v in range(case['num_vehicles'])]:
                    last=-1
                    for row in rows(journal):
                        if 'finish_us' in row:
                            assert row['start_us']>=last
                            last=row['finish_us']
                # Use the actual job row schema and reject double charging of RX.
                for row in rows('guidance_receipts'):
                    assert row['available_us']>=row['arrival_us']>=row['source_us']
                decision_durations=[]
                for row in rows('decisions'):
                    assert row['projected_finish_us']-row['start_us']==calibrated['local_us'][name]
                    decision_durations.append(row['projected_finish_us']-row['release_us'])
                db.close()
                covered=maxima['aggregation']<=calibrated['maximum_profiled_aggregation_messages'] and maxima['cap']<=calibrated['maximum_profiled_cam_messages']
                result=dict(case_id=cid,profile_id=pid,agent=name,n=case['num_vehicles'],m=case['num_channels'],
                    slots=320,compute_budget_hash=budget['budget_hash'],decision_us=calibrated['local_us'][name],
                    server_us=calibrated['server_us'],input_message_maxima=maxima,profiled_input_envelope_covered=covered,
                    actual_decisions=actor.decisions,decision_response=quantiles(decision_durations),
                    control_link=summary['guidance']['control_link'] if 'guidance' in summary else None,
                    simulation_process_memory=probe.result(),
                    memory_scope='sequential event simulator including bounded physics chunk, frozen predictors/actors, SQLite journals and genuine unbounded control FIFO backlog; not native server-only deployment RSS',
                    ledger=summary['ledger'],summary=str((folder/'summary.json').relative_to(root)))
                protocol.write_json(folder/'calibration_check.json',result,root)
                results.append(result)
                print(f'W6 calibrated {cid} {name}: {actor.decisions} decisions, envelope={covered}',flush=True)
                del actor;gc.collect()
            del dqi;gc.collect()
    return results


def resource_budget(value,budget,actor_root):
    root=protocol.output_root(value['entry'])
    # Dimension is taken from sealed task specs, never inferred from the number of decisions (CPU busy can change it).
    records=[]
    for task in (actor_root/'pilot_actors').glob('*/attempt_0001'):
        spec=protocol.read_json(task/'task.json')['spec'];n=spec['case']['num_vehicles']
        result=protocol.read_json(task/'result.json')
        for summary in [result['training'],*result['evaluations']]:
            records.append(dict(bytes=summary['ledger']['bytes'],vt_slots=n*summary['slots'],
                wall=summary.get('rl_train_loop_wall_seconds') or summary.get('held_out_eval_wall_seconds')))
    mean_density=sum(r['bytes'] for r in records)/sum(r['vt_slots'] for r in records)
    max_density=max(r['bytes']/r['vt_slots'] for r in records)
    e=value['entry'];b=e['rl_budget'];conditions=protocol.conditions(e)
    train_vt=sum(c['num_vehicles'] for c in conditions)*len(protocol.AGENTS)*len(e['rl_seeds'])*b['train_slots']
    eval_vt=sum(c['num_vehicles'] for c in conditions)*len(protocol.AGENTS)*len(e['rl_seeds'])*b['eval_episodes']*(b['warmup_slots']+b['scored_slots'])
    cross_tasks=[task for task in protocol.task_matrix(e) if task['task_kind']=='cross_eval']
    by_id={c['condition_id']:c['num_vehicles'] for c in conditions}
    cross_vt=sum(by_id[task['case_id']] for task in cross_tasks)*b['eval_episodes']*(b['warmup_slots']+b['scored_slots'])
    total=train_vt+eval_vt+cross_vt
    dataset=value['resource_estimates']['all_dataset_array_lower_bound_bytes']
    reserve=e['storage']['disk_reserve_bytes'];free=shutil.disk_usage(protocol.ROOT).free
    memories=[];times=[]
    for case in protocol.profile_cases(e):
        for role in ('server',*protocol.AGENTS):
            folder=root/'profiles'/case['profiling_id']
            record=protocol.read_json(folder/f'{role}_memory/result.json')
            memories.append(dict(case_id=case['profiling_id'],role=role,**record['memory']))
            timing=protocol.read_json(folder/f'{role}_timing/result.json')
            for name,stats in timing['workloads'].items():
                times.append(dict(case_id=case['profiling_id'],n=case['num_vehicles'],m=case['num_channels'],role=role,workload=name,
                    p50_us=stats['p50_us'],p95_us=stats['p95_us'],budget_us=stats['budget_us'],samples=stats['samples']))
    protocol.write_csv(root/'workload_summary.csv',times,root)
    protocol.write_json(root/'memory_summary.json',dict(records=memories),root)
    peak_rss=max(r['rss_sampled_peak_bytes'] for r in memories)
    peak_cuda=max(r['cuda_reserved_peak_bytes'] for r in memories)
    record=dict(stage='pilot_projection_not_formal_capacity_proof',research_evidence=False,
        observed_w5_ledger_bytes=sum(r['bytes'] for r in records),observed_w5_vt_slots=sum(r['vt_slots'] for r in records),
        raw_sqlite_bytes_per_vt_slot_weighted_mean=mean_density,raw_sqlite_bytes_per_vt_slot_max_observed=max_density,
        planned_formal_vt_slots=dict(training=train_vt,own_evaluation=eval_vt,cross_evaluation=cross_vt,total=total),
        projected_raw_sqlite_bytes_at_mean=math_ceil(mean_density*total),
        projected_raw_sqlite_bytes_at_max_observed=math_ceil(max_density*total),
        dataset_array_lower_bound_bytes=dataset,disk_reserve_bytes=reserve,observed_free_disk_bytes=free,
        raw_sqlite_storage_gate_passed=free>=max_density*total+dataset+reserve,
        largest_isolated_native_rss_peak_bytes=peak_rss,largest_pytorch_reserved_peak_bytes=peak_cuda,
        resource_action='W7 must validate a smaller lossless archive/retention strategy or allocate sufficient storage before formal launch',
        offline_training_memory='Replay/optimizer training peak is not the deployment-only RSS; existing shape estimates remain until formal training pilot',
        limitations=['Raw format projection uses short W5 pilots with diagnostic durations; it is not a bound or a measured formal result',
            'Dataset bytes are a lower bound; model/checkpoint/archive metadata and interrupted attempts add space',
            'CPU RSS includes runtime; CUDA allocator peaks omit driver/context and desktop app VRAM',
            'Full-run control backlog and policy cost drift remain W7/formal verification obligations'])
    protocol.write_json(root/'resource_budget.json',record,root)
    return record


def math_ceil(value):
    import math
    return math.ceil(value)
