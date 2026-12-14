import csv
from datetime import datetime, timedelta, timezone
import hashlib
from pathlib import Path
import time

import numpy as np
import pandas as pd

from cvn_rl.experiments.vt_pu_recovery_pilot_v1 import engine as previous
from cvn_rl.experiments.vt_pu_recovery_pilot_v1.theta import replace_theta
from cvn_rl.experiments.vt_pu_robustness_v1 import protocol as original
from cvn_rl.experiments.vt_pu_robustness_v1.execution import compare_original_metrics, runtime_metadata
from cvn_rl.experiments.vt_pu_robustness_v1.policies import load_policy, state_hash
from cvn_rl.experiments.vt_pu_robustness_v1.guidance import configure_trace
from cvn_rl.experiments.vt_pu_robustness_v1.scenarios import load_view
from cvn_rl.simulation.revision_physics_spec import array_hash, digest, file_hash, read_json, write_json
from .environment import cap_variant, fixed_bundle_hash, fixed_trace_hash, make_env, PowerMaskMetrics

ROOT = original.ROOT
DOC = original.DOC
CONFIG = ROOT / 'configs/r2_r02c01_r05c03_vt_pu_power_mask_pilot_v1.json'
CONTRACT = DOC / 'design/recovery_power_mask_pilot_contract_20261014.md'
METRICS = previous.METRICS + ['mean_queue_packets_per_vt', 'forced_idle_rate',
    'configured_ul_feasible_fraction', 'configured_ol_mode_feasible_fraction',
    'low_power_ul_goodput_mbps', 'low_power_ul_transmissions', 'severe_ul_active_rate']


def tasks(c):
    return [dict(task_id=f'{v["variant_id"]}_{cid}_eval{e}_policy{p}',
        variant_id=v['variant_id'], condition_id=cid, evaluation_seed=e, policy_seed=p)
        for cid in c['condition_ids'] for e in c['evaluation_seeds']
        for v in c['variants'] for p in c['policy_seeds']]


def context():
    c = read_json(CONFIG)
    expected = [('R0', 2, .2, None), ('R1', 2, .2, .5), ('R2', 4, .2, .5),
                ('R3', 4, .05, .5), ('R4', 2, .05, .5), ('R5', 37, .01, .5)]
    if (c['version'] != 'vt_pu_power_mask_pilot_v1' or c['policy_seeds'] != [1, 3, 5]
        or c['evaluation_seeds'] != [860101, 860113, 860125]
        or c['condition_ids'] != ['reference_60', 'joint_margin_2']
        or c['warmup_slots'] != 500 or c['scored_slots'] != 5000
        or c['theta_source'] != 'previous_P2_causal_markov' or c['underlay_theta_min'] is not None
        or c['variants'] != [dict(variant_id=i, margin=k, power_floor=f, overlay_theta_min=o)
                            for i, k, f, o in expected]):
        raise ValueError('fixed six-configuration pilot differs')
    parent = previous.context()
    vf = previous.read(parent, parent['root'] / 'verification.json')
    pf = previous.read(parent, parent['root'] / 'pilot_protocol_frozen.json')
    af = previous.read(parent, parent['root'] / 'analysis_manifest.json')
    if not vf['passed'] or vf['episodes'] != 54:
        raise ValueError('verified previous theta pilot required')
    protected = {**parent['protected'], **parent['sources'], **pf['prepared_files'], **af['outputs']}
    for name in ['verification.json', 'pilot_protocol_frozen.json', 'analysis_manifest.json']:
        path = parent['root'] / name; protected[str(path)] = file_hash(path)
    for task in previous.tasks(parent['config']):
        path = parent['root'] / 'episodes' / f'{task["task_id"]}.json'
        previous.read(parent, path); protected[str(path)] = file_hash(path)
    calibration = DOC / 'results_review/next_recovery_pilot_calibration_20261014.json'
    if read_json(calibration)['upper_boundary_candidate'] != 37:
        raise ValueError('boundary candidate evidence differs')
    protected[str(calibration)] = file_hash(calibration)
    original.verify_files(protected)
    root = ROOT / c['output_root']
    if root.resolve() != ROOT / 'results/revision_round2/r2_r02c01_r05c03_vt_pu_power_mask_pilot_v1':
        raise ValueError('dedicated output root required')
    sources = {str(p): file_hash(p) for p in [CONFIG, CONTRACT,
        ROOT / 'scripts/vt_pu_power_mask_pilot_v1.py', ROOT / 'tests/test_vt_pu_power_mask_pilot_v1.py',
        *sorted(Path(__file__).parent.glob('*.py'))]}
    return dict(config=c, root=root, parent=parent, base=parent['base'], sources=sources,
        protected=protected, signature=digest(dict(config=c, parent_signature=parent['signature'],
                                                  sources=sources, protected_files=protected)))


def check(ctx):
    original.verify_files(ctx['sources']); original.verify_files(ctx['protected'])


def write(ctx, path, data):
    return original.signed_write(path, ctx, data)


def read(ctx, path):
    return original.signed_read(path, ctx)


def progress(ctx, status, completed=0, **fields):
    write_json(ctx['root'] / 'progress.json', dict(status=status, completed=completed, total=108,
        signature=ctx['signature'], updated=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
        **fields))


def source_case(ctx, cid, seed):
    condition = next(c for c in ctx['base']['config']['conditions'] if c['condition_id'] == cid)
    bundle = load_view(ctx['base'], condition, seed)
    case = original.signed_read(ctx['base']['root'] / 'formal/views' / cid / f'eval{seed}/case.json', ctx['base'])
    with np.load(ctx['parent']['root'] / 'theta/P2' / f'eval{seed}.npz', allow_pickle=False) as z:
        theta = {k: z[k] for k in z.files}
    return bundle, case['entry'], theta


def case_trace(ctx, bundle, seed, theta):
    trace = configure_trace(ctx['base'], bundle, 60, seed)
    identity = next(v for v in ctx['parent']['config']['variants'] if v['variant_id'] == 'P2')
    return replace_theta(trace, theta, identity)


def prepare_and_freeze(ctx):
    path = ctx['root'] / 'pilot_protocol_frozen.json'
    if path.exists():
        frozen = read(ctx, path); original.verify_files(frozen['prepared_files']); return frozen
    if not read(ctx, ctx['root'] / 'validation.json')['passed']:
        raise ValueError('behavior tests required')
    progress(ctx, 'preparing')
    cases = []
    for cid in ctx['config']['condition_ids']:
        for seed in ctx['config']['evaluation_seeds']:
            source, entry, theta = source_case(ctx, cid, seed)
            fixed = fixed_bundle_hash(source)
            original_trace = case_trace(ctx, source, seed, theta)
            trace_hash = fixed_trace_hash(original_trace)
            for v in ctx['config']['variants']:
                b, new_entry = cap_variant(source, entry, v['margin'])
                tr = case_trace(ctx, b, seed, theta)
                if fixed_bundle_hash(b) != fixed or fixed_trace_hash(tr) != trace_hash:
                    raise AssertionError('a non-cap input changed')
                cases.append(dict(condition_id=cid, evaluation_seed=seed, variant=v,
                    fixed_physical_hash=fixed, fixed_non_cap_trace_hash=trace_hash,
                    cap_hash=array_hash({'cap_mw': b.arrays['cap_mw'], 'power_cap': b.arrays['power_cap']}),
                    modified_spec_hash=b.spec_hash, protection_margin=new_entry['physics']['protection_margin']))
    write(ctx, ctx['root'] / 'cases.json', dict(cases=cases, count=36))
    rows = tasks(ctx['config'])
    with (ctx['root'] / 'tasks.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    prepared = {str(ctx['root']/n): file_hash(ctx['root']/n) for n in ['cases.json', 'tasks.csv', 'validation.json']}
    check(ctx)
    return write(ctx, path, dict(task_count=108, training_tasks=0, independent_confirmation=False,
        config=ctx['config'], prepared_files=prepared, sources=ctx['sources'], protected_files=ctx['protected'],
        parent_signature=ctx['parent']['signature'], source_signature=ctx['base']['signature']))


def evaluate_episode(ctx, agent, bundle, trace, variant):
    started = time.perf_counter(); warmup = 500
    if bundle.slots != 5500 or agent.input_dim != 77:
        raise ValueError('complete original observation episode required')
    env = make_env(ctx['base'], trace, bundle, variant, warmup)
    obs, infos = env.reset(); agent.reset_episode(); agent.set_eval_mode(True)
    before = state_hash(agent); counters = PowerMaskMetrics(); carry = 0
    hashes = {k: hashlib.sha256() for k in ['actions', 'service', 'queue', 'reward', 'observations', 'masks']}
    for t in range(bundle.slots):
        if t == warmup:
            carry = sum(sum(pkt[1] < warmup for pkt in q) for q in env.queues)
        backlog = np.array([bool(q) for q in env.queues])
        actions = agent.select_actions(obs, infos)
        nxt, reward, _, record = env.step(actions)
        for k, value in dict(actions=actions, service=record['served_bits'], queue=record['queue_lengths'],
                            reward=reward, observations=obs, masks=np.stack([i['action_mask'] for i in infos])).items():
            hashes[k].update(np.ascontiguousarray(value).tobytes())
        if t >= warmup:
            counters.add(env, obs, infos, actions, reward, record, backlog)
        obs, infos = nxt, env.agent_infos()
    result = counters.metrics(); carryout = sum(len(q) for q in env.queues)
    if result['generated_packets'] + carry != result['dropped_packets'] + result['completed_packets'] + carryout:
        raise AssertionError('packet ledger does not balance')
    if state_hash(agent) != before or agent.env_steps != 0 or len(agent.replay) or getattr(agent, 'update_count', 0):
        raise AssertionError('evaluation learned or changed parameters')
    result.update(carry_in_packets=carry, carry_out_packets=carryout,
        unfinished_scored_arrivals=result['generated_packets'] - result['dropped_packets'] - result['completed_scored_arrivals'],
        evaluation_parameters_frozen=True, frozen_parameter_hash=before, exploration_epsilon=0.,
        cqi_reference_mbps=ctx['base']['prepared']['references']['raw_link_q95'], dqi_reference_mbps=.7980265021324158,
        policy_input_cutoff='CQI=t-1; frozen DQI history200; previous P2 causal Markov theta',
        neural_training_tasks=0, compared_original_fields=[], wall_seconds=time.perf_counter()-started,
        behavior_hashes={k: h.hexdigest() for k, h in hashes.items()})
    return result


def run(ctx):
    frozen = prepare_and_freeze(ctx)
    agents = {p: load_policy(ctx['base'], p) for p in ctx['config']['policy_seeds']}
    done = 0; durations = []; loaded_key = None
    for task in tasks(ctx['config']):
        path = ctx['root'] / 'episodes' / f'{task["task_id"]}.json'
        if path.exists():
            row = read(ctx, path)
            if row['task'] != task or not row['evaluation_parameters_frozen']:
                raise ValueError('incompatible completed task')
            done += 1; continue
        key = (task['condition_id'], task['evaluation_seed'])
        if key != loaded_key:
            source, entry, theta = source_case(ctx, *key); loaded_key = key
        v = next(v for v in ctx['config']['variants'] if v['variant_id'] == task['variant_id'])
        bundle, _ = cap_variant(source, entry, v['margin'])
        trace = case_trace(ctx, bundle, key[1], theta)
        progress(ctx, 'running', done, current=task['task_id'],
                 eta_seconds=float(np.mean(durations))*(108-done) if durations else None)
        result = evaluate_episode(ctx, agents[task['policy_seed']], bundle, trace, v)
        compared = []
        if v['variant_id'] == 'R0':
            prior = previous.read(ctx['parent'], ctx['parent']['root'] / 'episodes' /
                f'P2_{key[0]}_eval{key[1]}_policy{task["policy_seed"]}.json')
            compared = compare_original_metrics(result, prior)
            if (result['behavior_hashes'] != prior['behavior_hashes'] or
                result['sample_distributions'] != prior['sample_distributions']):
                raise AssertionError('R0 does not reproduce previous P2 trajectory')
        write(ctx, path, dict(**{k: x for k, x in result.items() if k != 'compared_original_fields'},
            task=task, variant=v, compared_original_fields=compared, development_evidence=True,
            independent_confirmation=False, theta_source='analytic_known_parameter_markov_P2',
            runtime=runtime_metadata(ctx['base'])))
        done += 1; durations.append(result['wall_seconds'])
        message = f'{done}/108 {task["task_id"]} {result["wall_seconds"]:.2f}s'
        print(message, flush=True)
        with (ctx['root'] / 'run.log').open('a', encoding='utf-8') as f:
            f.write(message + '\n')
    original.verify_files(frozen['prepared_files']); check(ctx)
    report(ctx); result = verify(ctx); progress(ctx, 'completed', 108)
    return result


def episode_frame(ctx):
    rows = []
    for task in tasks(ctx['config']):
        r = read(ctx, ctx['root']/'episodes'/f'{task["task_id"]}.json')
        if r['task'] != task:
            raise ValueError('episode task mismatch')
        seconds = r['scored_slots']*.001
        r.update(underlay_goodput_mbps=r['underlay_served_bits']/seconds/1e6,
                 overlay_goodput_mbps=r['overlay_served_bits']/seconds/1e6,
                 low_power_ul_goodput_mbps=r['low_power_ul_served_bits']/seconds/1e6,
                 contention_loss_fraction=r['contention_lost_count']/r['attempted_count'] if r['attempted_count'] else None)
        rows.append({**task, **{k: r[k] for k in METRICS},
            'original_fields_matched': len(r['compared_original_fields']),
            'evaluation_parameters_frozen': r['evaluation_parameters_frozen'],
            'zero_ul_active_exposure': r['ul_active_channel_slots'] == 0, 'wall_seconds': r['wall_seconds']})
    return pd.DataFrame(rows)


def report(ctx):
    df = episode_frame(ctx); folder = ctx['root']/'tables'; folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder/'episode_metrics.csv', index=False)
    summary = df.groupby(['condition_id','variant_id'])[METRICS].agg(lambda x: x.mean(skipna=False)).reset_index()
    zero = df.groupby(['condition_id','variant_id']).zero_ul_active_exposure.sum()
    summary['zero_ul_active_exposure_episodes'] = [int(zero.loc[(r.condition_id,r.variant_id)]) for _,r in summary.iterrows()]
    summary.to_csv(folder/'condition_summary.csv', index=False)
    df.groupby(['condition_id','variant_id','policy_seed'])[METRICS].agg(lambda x:x.mean(skipna=False)).to_csv(folder/'policy_seed_summary.csv')
    pairs = [('R1','R0'),('R2','R1'),('R3','R2'),('R4','R1'),('R3','R4'),('R5','R3')]
    deltas = []
    for cid in ctx['config']['condition_ids']:
        for a,b in pairs:
            x=df[(df.condition_id==cid)&(df.variant_id==a)].set_index(['policy_seed','evaluation_seed'])
            y=df[(df.condition_id==cid)&(df.variant_id==b)].set_index(['policy_seed','evaluation_seed'])
            for m in METRICS:
                d=x[m]-y[m]
                deltas.append(dict(condition_id=cid,treatment=a,control=b,metric=m,
                    paired_mean_delta=d.mean(skipna=False),min_case_delta=d.min(skipna=False),
                    max_case_delta=d.max(skipna=False),paired_cases=len(d)))
    pd.DataFrame(deltas).to_csv(folder/'paired_changes.csv', index=False)
    lines=['# 功率保护与动作门槛开发pilot','',
        '108个episode；冻结D seed1/3/5 × 开发trace860101/860113/860125 × reference/joint × 六配置。',
        '全部使用上一轮P2因果Markov θ。新增训练0，非独立确认。', '',
        '| 情境 | 配置 | κ | UL功率门槛 | OL θ门槛 | Goodput Mbps | PLR | PU访问违规 | PU活跃超限 | UL条件风险 | UL Goodput |',
        '|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|']
    for _,r in summary.iterrows():
        v=next(v for v in ctx['config']['variants'] if v['variant_id']==r.variant_id)
        risk='NA' if pd.isna(r.underlay_active_interference_rate) else f'{r.underlay_active_interference_rate*100:.2f}%'
        lines.append(f'| {r.condition_id} | {r.variant_id} | {v["margin"]} | {v["power_floor"]} | '
            f'{v["overlay_theta_min"]} | {r.goodput_mbps:.2f} | {r.plr*100:.2f}% | '
            f'{r.pu_access_rate*100:.2f}% | {r.pu_active_interference_rate*100:.2f}% | {risk} | {r.underlay_goodput_mbps:.2f} |')
    lines+=['','每条件配置宏平均3×3；率NA不记0；完整暴露、低功率服务、严重尾部、队列、争用及seed差见tables。',
        'configured_ul_feasible_fraction按实际门槛；继承的underlay_feasible_fraction仍是旧.2诊断，不混用。',
        'κ37来自已查看开发池q99，只作强保护边界，不保证任何风险分母≤1%。',
        'OL θ硬门槛是显式扩展；原稿件和原实验未改。P2解析预测不能充当神经模型已修复的正式证据。',
        '配对R5−R3同时改变κ和功率门槛，不能归为单因素效应。其余对照按表的明确变更解释。',
        '目标PLR约16.07%、访问违规≤1%；完整性通过不表示性能目标已达。']
    path=ctx['root']/'report.md'; path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return write(ctx,ctx['root']/'analysis_manifest.json',dict(passed=True,episodes=108,
        outputs={str(p):file_hash(p) for p in [path,*folder.glob('*.csv')]},training_tasks=0,independent_confirmation=False))


def verify(ctx):
    frozen=read(ctx,ctx['root']/'pilot_protocol_frozen.json'); original.verify_files(frozen['prepared_files'])
    analysis=read(ctx,ctx['root']/'analysis_manifest.json'); original.verify_files(analysis['outputs'])
    df=episode_frame(ctx)
    if len(df)!=108 or df.task_id.nunique()!=108 or not df.evaluation_parameters_frozen.all():
        raise AssertionError('incomplete frozen pilot')
    if not (df[df.variant_id=='R0'].original_fields_matched>=82).all():
        raise AssertionError('R0 replay incomplete')
    expected=df.groupby(['condition_id','variant_id'])[METRICS].agg(lambda x:x.mean(skipna=False))
    observed=pd.read_csv(ctx['root']/'tables/condition_summary.csv').set_index(['condition_id','variant_id'])
    np.testing.assert_allclose(observed.loc[expected.index,METRICS],expected,rtol=1e-10,atol=1e-10,equal_nan=True)
    check(ctx)
    return write(ctx,ctx['root']/'verification.json',dict(passed=True,episodes=108,baseline_replayed_episodes=18,
        training_tasks=0,protected_files_unchanged=len(ctx['protected']),independent_confirmation=False,
        numerical_integrity_is_not_performance_success=True))
