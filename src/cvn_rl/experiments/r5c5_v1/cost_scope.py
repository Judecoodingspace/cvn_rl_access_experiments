"""Active lightweight cost scope. No training or episode execution in this resolver."""
from pathlib import Path
import re
from . import protocol
from .schema import state_spec
from .storage_budget import episode_bound

CONFIG='configs/r2_r05c05_cost_probe_v1.json'
BACKBONES=['proposed_esn_ddqn','ddqn_no_esn']
COMPUTE_CASES=['P00','P02','P04','P05','P06','P07']
EVENT_CASES=['P00','P07','P05']
HISTORICAL_RL=['independent_ddqn','proposed_esn_ddqn','dqn','ddqn_no_esn','lstm_ddqn',
               'sac_discrete','ppo_discrete','tabular_q_learning']


def validate(entry):
    expected=dict(protocol_version='r5c5_cost_probe_v1',contract_version='0.11',
        work_kind='frozen_checkpoint_cost_measurement',allow_training=False,allow_data_preparation=False,
        backbones=BACKBONES,compute_profile_ids=COMPUTE_CASES,event_profile_ids=EVENT_CASES,
        event_mac_modes=['priority_winner','slotted_random_backoff'],environment_seeds=[600101,600102,600103],
        episode_slots=2000,warmup_slots=500,input_branch='stress',stack_delay_us=0,retention_mode='metrics',
        new_output_cap_bytes=2*1024**3,primary_output='one_stage_cost_table')
    for key,value in expected.items():protocol._same(entry.get(key),value,'cost_scope.'+key)
    required={'new_rl_training','new_predictor_training','new_label_dataset','retrained_policy_comparison',
        'full_cross_evaluation','default_six_point_stack_scan','per_step_debug_json_retention','learning_performance_claims'}
    if set(entry['excluded'])!=required:raise ValueError('cost scope exclusions changed')
    for value in [entry['base_physics_and_schema_config'],entry['historical_table'],entry['historical_table_tex'],
                  entry['historical_e4_root'],*entry['parents'].values()]:
        if not isinstance(value,str) or not (protocol.ROOT/value).resolve().is_relative_to(protocol.ROOT):
            raise ValueError('cost input outside workspace')
    if set(entry['parents'])!={'dqi','occupancy','actors','profiling','metrics_validation'}:raise ValueError('cost parents missing')


def tasks(entry):
    validate(entry);rows=[]
    for pid in entry['compute_profile_ids']:
        for role in ['server',*entry['backbones']]:
            for mode in ('timing','memory'):
                rows.append(dict(task_id=f'reuse_{pid}_{role}_{mode}',kind='reuse_existing_profile',profile_id=pid,
                    backbone=role,mode=mode,seed='',slots=0,warmup_slots=0,status='read_only_reference'))
    for pid in entry['event_profile_ids']:
        for agent in entry['backbones']:
            for mac in entry['event_mac_modes']:
                for seed in entry['environment_seeds']:
                    rows.append(dict(task_id=f'eval_{pid}_{agent}_{mac}_{seed}',kind='evaluate_frozen_episode',profile_id=pid,
                        backbone=agent,mode=mac,seed=seed,slots=entry['episode_slots'],warmup_slots=entry['warmup_slots'],status='planned'))
    rows.append(dict(task_id='export_one_cost_table',kind='export_table',profile_id='',backbone='',mode='',seed='',slots=0,warmup_slots=0,status='planned'))
    return rows


def counts(entry):
    rows=tasks(entry)
    return dict(new_rl_training=0,new_predictor_training=0,new_dataset_generation=0,
        reused_profile_bundles=sum(r['kind']=='reuse_existing_profile' for r in rows),
        frozen_event_episodes=sum(r['kind']=='evaluate_frozen_episode' for r in rows),
        primary_tables=1,historical_rl_backbones=8,new_real_checkpoint_backbones=2)


def space_plan(entry,profiles):
    events=[r for r in tasks(entry) if r['kind']=='evaluate_frozen_episode']
    numeric=planning=vt_slots=0
    for task in events:
        n=profiles[task['profile_id']]['num_vehicles'];bound=episode_bound(n,task['slots'])
        numeric+=bound['numeric_payload_upper_bytes'];planning+=bound['total_planning_upper_bytes'];vt_slots+=n*task['slots']
    small_artifacts=16*1024**2;retry=(planning+small_artifacts+4)//5
    total=planning+small_artifacts+retry
    return dict(scope='incremental outputs of this cost-only plan; existing parents referenced in place',
        frozen_event_episodes=len(events),physical_slots=sum(r['slots'] for r in events),vt_slots=vt_slots,
        numeric_payload_upper_bytes=numeric,events_with_2MiB_metadata_allowance_bytes=planning,
        table_manifest_allowance_bytes=small_artifacts,retry_allowance_bytes=retry,
        new_output_planning_bytes=total,new_output_cap_bytes=entry['new_output_cap_bytes'],
        within_output_cap=total<=entry['new_output_cap_bytes'],
        new_label_data_bytes=0,new_training_history_bytes=0,copy_parent_artifacts=False,
        limitations=['schema/release-count bound for compact metrics; not measured output of the 36 planned episodes',
            '20% retry allowance and 16MiB table/manifest allowance are planning limits',
            'old 52GiB/140GiB full-plan budgets are retired; existing parent directories are not recopied'])


def _parent(value):
    p=(protocol.ROOT/value).resolve()
    if p.parent!=protocol.ROOT/'tmp' or not p.name.startswith('r5c5_preflight_v1'):raise ValueError('isolated read-only parent required')
    return p


def resolve(*,config=CONFIG,output='tmp/r5c5_preflight_v1_cost_scope_20261015'):
    entry=protocol.read_json(protocol.ROOT/config);validate(entry)
    if not re.fullmatch(r'tmp/r5c5_preflight_v1_cost_scope(?:_[a-z0-9]+)*',output):raise ValueError('new cost-scope metadata namespace required')
    root=(protocol.ROOT/output).resolve()
    if root.exists():raise ValueError('cost-scope output already exists; use a new root')
    parents={k:_parent(v) for k,v in entry['parents'].items()}
    base=protocol.read_json(protocol.ROOT/entry['base_physics_and_schema_config'])
    by_id={c['profiling_id']:c for c in protocol.profile_cases(base)}
    old=protocol.read_json(parents['profiling']/'resolved_protocol.json')
    old_manifest=protocol.read_json(parents['profiling']/'w6_artifact_manifest.json')
    for name,sha in old['protected_hashes'].items():
        if protocol.file_hash(protocol.ROOT/name)!=sha:raise ValueError('protected shared source changed')
    # Old compute provenance remains old: no re-signing of the W6 protocol.
    kernels={}
    for name in ('workloads','state','local_actor','predictors','guidance','messages','workers','clock','mac','packets','history','physics_stream'):
        path=f'src/cvn_rl/experiments/r5c5_v1/{name}.py'
        if protocol.file_hash(protocol.ROOT/path)!=old['source_hashes'][path]:raise ValueError('compute kernel changed; affected profile must be remeasured')
        kernels[path]=old['source_hashes'][path]
    from .profiling import actor_folder
    checkpoint_rows=[];profile_rows=[];memory_rows=[];compute_rows=[];selected_files={}
    for pid in entry['compute_profile_ids']:
        case=by_id[pid]
        for agent in entry['backbones']:
            folder=actor_folder(parents['actors'],case,agent);meta=protocol.read_json(folder/'policy_meta.json')
            if meta['identity_hash']!=protocol.digest({k:v for k,v in meta.items() if k!='identity_hash'}):raise ValueError('policy identity mismatch')
            if (meta['name'],meta['n'],meta['m'],meta['schema'])!=(agent,case['num_vehicles'],case['num_channels'],state_spec(case['num_channels'])):
                raise ValueError('policy shape/schema mismatch')
            if protocol.file_hash(folder/'policy.pt')!=meta['weights_sha256']:raise ValueError('policy weight changed')
            checkpoint_rows.append(dict(profile_id=pid,n=case['num_vehicles'],m=case['num_channels'],backbone=agent,
                input_dim=meta['schema']['input_dim'],actions=meta['schema']['num_actions'],checkpoint=str((folder/'policy.pt').relative_to(protocol.ROOT)),
                weights_sha256=meta['weights_sha256'],training_stage=meta['stage'],train_slots=meta['train_slots'],new_training_required=False))
        for role in ('server',*entry['backbones']):
            for mode in ('timing','memory'):
                rel=f'profiles/{pid}/{role}_{mode}/result.json';path=parents['profiling']/rel
                if protocol.file_hash(path)!=old_manifest['files'][rel]:raise ValueError('W6 profile result changed')
                item=protocol.read_json(path)
                if item['protocol_hash']!=old['protocol_hash']:raise ValueError('W6 profile identity mismatch')
                if item['case']!=case:raise ValueError('profile N/M/regime mismatch')
                if role in entry['backbones']:
                    ck=next(r for r in checkpoint_rows if r['profile_id']==pid and r['backbone']==role)
                    if item['identity']['policy_sha256']!=ck['weights_sha256']:raise ValueError('profile checkpoint mismatch')
                selected_files[str(path.relative_to(protocol.ROOT))]=protocol.file_hash(path)
                profile_rows.append(dict(profile_id=pid,role=role,mode=mode,path=str(path.relative_to(protocol.ROOT)),
                    original_protocol_hash=item['protocol_hash'],new_measurement=False))
                if mode=='memory':
                    memory_rows.append(dict(profile_id=pid,n=case['num_vehicles'],m=case['num_channels'],role=role,
                        rss_peak_bytes=item['memory']['rss_sampled_peak_bytes'],cuda_allocated_peak_bytes=item['memory']['cuda_allocated_peak_bytes'],
                        cuda_reserved_peak_bytes=item['memory']['cuda_reserved_peak_bytes'],source=str(path.relative_to(protocol.ROOT))))
                    continue
                raw=path.parent/'raw_calls.csv';raw_rel=raw.relative_to(parents['profiling']).as_posix()
                if protocol.file_hash(raw)!=old_manifest['files'][raw_rel]:raise ValueError('W6 raw timing samples changed')
                selected_files[str(raw.relative_to(protocol.ROOT))]=protocol.file_hash(raw)
                if role=='server':
                    scopes=[f'aggregation_messages_{case["num_vehicles"]}',f'cap_messages_{case["num_vehicles"]}','dqi_full_B1','occupancy_full_BM']
                else:
                    scopes=['local_full_ready_epsilon0','q_forward_B1_diagnostic','rx_cap_full','rx_dqi_full','rx_theta_full']
                    if role=='proposed_esn_ddqn':scopes.append('esn_update_diagnostic')
                for scope in scopes:
                    stat=item['workloads'][scope]
                    compute_rows.append(dict(profile_id=pid,n=case['num_vehicles'],m=case['num_channels'],role=role,scope=scope,
                        p50_us=stat['p50_us'],p95_us=stat['p95_us'],samples=stat['samples'],budget_max_round_p95_us=stat['budget_us'],
                        diagnostic='diagnostic' in scope,device=item['device'],threads=item['torch_threads'],source=str(path.relative_to(protocol.ROOT))))
    e4=protocol.ROOT/entry['historical_e4_root']
    old_weights=[p for p in e4.rglob('*') if p.is_file() and p.suffix in {'.pt','.pth','.pkl','.npz'}]
    inventory=[dict(backbone=name,is_rl=True,new_checkpoint_available=name in entry['backbones'],
        historical_reference=True,old_e4_checkpoint_present=bool(old_weights),
        status='ready_in_w5' if name in entry['backbones'] else 'historical_only_no_matching_checkpoint_in_e4_root') for name in HISTORICAL_RL]
    inventory.extend(dict(backbone=name,is_rl=False,new_checkpoint_available=False,historical_reference=True,
        old_e4_checkpoint_present=False,status='fixed_reference_no_learned_weights') for name in ('fixed_overlay','fixed_underlay'))
    space=space_plan(entry,by_id)
    if not space['within_output_cap']:raise ValueError('cost scope exceeds incremental output cap')
    provenance=dict(original_w6_protocol_hash=old['protocol_hash'],unchanged_compute_kernels=kernels,
        selected_files=selected_files,historical_table_sha256=protocol.file_hash(protocol.ROOT/entry['historical_table']),
        legacy_e4_weight_files_found=len(old_weights),profile_raw_bytes_referenced=sum((protocol.ROOT/p).stat().st_size for p in selected_files if p.endswith('raw_calls.csv')),
        original_measurement_scope='W6 real pilot checkpoint profiling; host proxy, not on-vehicle hardware',
        original_budget_relabelled_as_formal=False)
    result=dict(kind='r5c5_cost_scope_resolved_v1',config=entry,task_counts=counts(entry),space_plan=space,
        profile_cases=[by_id[p] for p in entry['compute_profile_ids']],provenance=provenance,
        new_event_episodes_executed=0,preflight_passed=False,complete_table_ready=False,
        scope_state='design_and_read_only_profile_inventory',retired_full_training_tasks=70,retired_cross_evaluations=130)
    result['scope_hash']=protocol.digest(result)
    root.mkdir(parents=True)
    protocol.write_json(root/'resolved_cost_scope.json',result,root)
    protocol.write_json(root/'cost_space_plan.json',space,root)
    protocol.write_csv(root/'cost_task_matrix.csv',tasks(entry),root)
    protocol.write_csv(root/'checkpoint_inventory.csv',checkpoint_rows,root)
    protocol.write_csv(root/'historical_backbone_inventory.csv',inventory,root)
    protocol.write_csv(root/'profile_references.csv',profile_rows,root)
    protocol.write_csv(root/'compute_stage_data_preview.csv',compute_rows,root)
    protocol.write_csv(root/'memory_data_preview.csv',memory_rows,root)
    # Preview is compute-only: limited-event metrics are not fabricated from phase timings.
    lines=['# Cost-scope compute data preview','',
        'Read-only extraction from W6 pilot measurements. Event panel is pending new cost-scope preflight and 36 frozen episodes.',
        'Shared server stages are measured once per N/M; local ESN/Q rows are diagnostic, not added to the full package.',
        'All latency values below are pooled p50/p95 in microseconds, not max-round service budgets.','',
        '| N/M | role | workload | p50 us | p95 us | samples |','|---|---|---|---:|---:|---:|']
    lines.extend(f'| {r["n"]}/{r["m"]} | {r["role"]} | {r["scope"]} | {r["p50_us"]:.2f} | {r["p95_us"]:.2f} | {r["samples"]} |' for r in compute_rows)
    (root/'compute_stage_preview.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    files={p.relative_to(root).as_posix():protocol.file_hash(p) for p in root.rglob('*') if p.is_file()}
    protocol.write_json(root/'scope_artifact_manifest.json',dict(scope_hash=result['scope_hash'],files=files),root)
    return result
