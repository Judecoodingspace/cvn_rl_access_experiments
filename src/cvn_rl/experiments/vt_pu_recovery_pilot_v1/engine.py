from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path
import time

import numpy as np
import pandas as pd

from cvn_rl.simulation.revision_physics_spec import (
    array_hash, digest, file_hash, read_json, write_json,
)
from cvn_rl.experiments.vt_pu_robustness_v1 import protocol as original
from cvn_rl.experiments.vt_pu_robustness_v1.execution import (
    evaluate_episode, compare_original_metrics, runtime_metadata,
)
from cvn_rl.experiments.vt_pu_robustness_v1.guidance import configure_trace
from cvn_rl.experiments.vt_pu_robustness_v1.policies import load_policy
from cvn_rl.experiments.vt_pu_robustness_v1.scenarios import load_view, save_arrays
from .theta import causal_markov_theta, replace_theta, unchanged_trace_hash, theta_skill

ROOT = original.ROOT
CONFIG = ROOT / 'configs/r2_r02c01_r05c03_vt_pu_recovery_pilot_v1.json'
DOC = original.DOC
CONTRACT = DOC / 'design/recovery_theta_pilot_contract_20261014.md'
METRICS = ['goodput_mbps', 'plr', 'pu_access_rate', 'pu_active_interference_rate',
           'underlay_active_interference_rate', 'underlay_transmissions',
           'overlay_transmissions', 'underlay_goodput_mbps', 'overlay_goodput_mbps',
           'ol_access_count', 'ol_interference_count', 'ul_interference_count',
           'contention_loss_fraction', 'voluntary_idle_rate']


def tasks(config):
    return [dict(task_id=f'{v["variant_id"]}_{c}_eval{e}_policy{p}',
                 variant_id=v['variant_id'], condition_id=c, evaluation_seed=e, policy_seed=p)
            for c in config['condition_ids'] for e in config['evaluation_seeds']
            for v in config['variants'] for p in config['policy_seeds']]


def context():
    c = read_json(CONFIG)
    if (c['version'] != 'vt_pu_recovery_pilot_v1' or c['policy_seeds'] != [1, 3, 5]
            or c['evaluation_seeds'] != [860101, 860113, 860125]
            or c['condition_ids'] != ['reference_60', 'joint_margin_2']
            or c['warmup_slots'] != 500 or c['scored_slots'] != 5000
            or c['theta_start_slot'] != 50
            or c['protection_margin'] != 2 or c['underlay_power_cap_min'] != .2
            or c['overlay_theta_min'] is not None or c['underlay_theta_min'] is not None
            or c['variants'] != [
                dict(variant_id='P0', theta_source='original_frozen_neural', update_slots=10),
                dict(variant_id='P1', theta_source='causal_markov_one_step', update_slots=10),
                dict(variant_id='P2', theta_source='causal_markov_one_step', update_slots=1)]):
        raise ValueError('declared 54-episode diagnosis matrix differs')
    base = original.load_context(c['source_config'])
    frozen = original.require_frozen(base)
    analysis = original.signed_read(base['root'] / 'analysis_manifest.json', base)
    if c['traffic'] != {k: base['formal']['entry']['traffic'][k] for k in ['p01', 'p10']}:
        raise ValueError('known diagnostic parameters differ from declared PU generator')
    if c['theta_start_slot'] != base['formal']['entry']['prediction']['history_slots']:
        raise ValueError('common initial prediction availability differs')
    root = ROOT / c['output_root']
    if root.resolve() != ROOT / 'results/revision_round2/r2_r02c01_r05c03_vt_pu_recovery_pilot_v1':
        raise ValueError('dedicated pilot root required')
    sources = {str(p): file_hash(p) for p in [CONFIG, CONTRACT,
        ROOT / 'scripts/vt_pu_recovery_pilot_v1.py', ROOT / 'tests/test_vt_pu_recovery_pilot_v1.py',
        *sorted(Path(__file__).parent.glob('*.py'))]}
    protected = {**base['sources'], **base['inputs'], **frozen['cache_files'],
                 **analysis['inputs'], **analysis['outputs']}
    for name in ['protocol_frozen.json', 'analysis_manifest.json', 'verification.json']:
        path = base['root'] / name
        protected[str(path)] = file_hash(path)
    original.verify_files(protected)
    identity = dict(config=c, source_signature=base['signature'],
                    sources=sources, protected_files=protected)
    return dict(root=root, config=c, base=base, sources=sources, protected=protected,
                signature=digest(identity), identity=identity)


def check(ctx):
    original.verify_dependencies(ctx['base'])
    original.verify_files(ctx['sources'])
    original.verify_files(ctx['protected'])


def write(ctx, path, data):
    return original.signed_write(path, ctx, data)


def read(ctx, path):
    return original.signed_read(path, ctx)


def progress(ctx, status, completed=0, **fields):
    write_json(ctx['root'] / 'progress.json', dict(status=status, completed=completed,
               total=54, signature=ctx['signature'],
               updated=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
               **fields))


def prepare_and_freeze(ctx):
    path = ctx['root'] / 'pilot_protocol_frozen.json'
    if path.exists():
        frozen = read(ctx, path)
        original.verify_files(frozen['prepared_files'])
        return frozen
    validation = read(ctx, ctx['root'] / 'validation.json')
    if not validation['passed']:
        raise ValueError('behavior validation required before pilot')
    prepared = {}; case_rows = []
    for cid in ctx['config']['condition_ids']:
        condition = next(c for c in ctx['base']['config']['conditions'] if c['condition_id'] == cid)
        for seed in ctx['config']['evaluation_seeds']:
            bundle = load_view(ctx['base'], condition, seed)
            trace = configure_trace(ctx['base'], bundle, 60, seed)
            shared_hash = unchanged_trace_hash(trace)
            physical_hash = array_hash(bundle.arrays)
            for variant in ctx['config']['variants']:
                tr = trace
                if variant['variant_id'] != 'P0':
                    arrays = causal_markov_theta(trace.occupancy, **ctx['config']['traffic'],
                                                update_slots=variant['update_slots'],
                                                start_slot=ctx['config']['theta_start_slot'])
                    target = ctx['root'] / 'theta' / variant['variant_id'] / f'eval{seed}.npz'
                    if target.exists():
                        with np.load(target, allow_pickle=False) as z:
                            assert array_hash({k: z[k] for k in z.files}) == array_hash(arrays)
                    else:
                        save_arrays(target, arrays)
                    prepared[str(target)] = file_hash(target)
                    tr = replace_theta(trace, arrays, variant)
                if unchanged_trace_hash(tr) != shared_hash:
                    raise AssertionError('a non-theta input changed')
                if np.any(tr.theta_input_cutoff_slot >= np.arange(tr.slots)[:, None]):
                    raise AssertionError('current or future occupancy supplied to predictor')
                case_rows.append(dict(condition_id=cid, evaluation_seed=seed,
                    variant_id=variant['variant_id'], shared_non_theta_trace_hash=shared_hash,
                    shared_physical_hash=physical_hash, theta_hash=array_hash({'theta': tr.theta}),
                    **theta_skill(tr, 500, variant['update_slots'])))
    tasks_path = ctx['root'] / 'tasks.csv'
    rows = tasks(ctx['config'])
    with tasks_path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    skill_path = ctx['root'] / 'theta_skill.csv'
    pd.DataFrame(case_rows).to_csv(skill_path, index=False)
    for p in [tasks_path, skill_path, ctx['root'] / 'validation.json']:
        prepared[str(p)] = file_hash(p)
    check(ctx)
    return write(ctx, path, dict(task_count=54, training_tasks=0, independent_confirmation=False,
        prepared_files=prepared, sources=ctx['sources'], protected_files=ctx['protected'],
        config=ctx['config'], source_signature=ctx['base']['signature'],
        causal_note='BS t-1 state with known simulation parameters; held one-step forecasts; no current state oracle',
        theta_source_note='P1/P2 are analytic mechanism diagnostics, not newly trained neural models'))


def run(ctx):
    frozen = prepare_and_freeze(ctx)
    agents = {p: load_policy(ctx['base'], p) for p in ctx['config']['policy_seeds']}
    all_tasks = tasks(ctx['config']); completed = 0; elapsed = []; loaded_key = None
    bundle = trace = None
    for task in all_tasks:
        output = ctx['root'] / 'episodes' / f'{task["task_id"]}.json'
        if output.exists():
            prior = read(ctx, output)
            if prior['task'] != task or not prior['evaluation_parameters_frozen']:
                raise ValueError('incompatible completed pilot episode')
            completed += 1
            continue
        key = (task['condition_id'], task['evaluation_seed'])
        if key != loaded_key:
            condition = next(c for c in ctx['base']['config']['conditions'] if c['condition_id'] == key[0])
            bundle = load_view(ctx['base'], condition, key[1])
            trace = configure_trace(ctx['base'], bundle, 60, key[1])
            loaded_key = key
        variant = next(v for v in ctx['config']['variants'] if v['variant_id'] == task['variant_id'])
        tr = trace
        if task['variant_id'] != 'P0':
            with np.load(ctx['root'] / 'theta' / task['variant_id'] / f'eval{key[1]}.npz', allow_pickle=False) as z:
                tr = replace_theta(trace, {k: z[k] for k in z.files}, variant)
        progress(ctx, 'running', completed, current=task['task_id'],
                 eta_seconds=float(np.mean(elapsed)) * (54 - completed) if elapsed else None)
        metric = evaluate_episode(ctx['base'], agents[task['policy_seed']], bundle, tr, diagnostics=True)
        compared = []
        if task['variant_id'] == 'P0':
            baseline_id = original.task_id(key[0], key[1], task['policy_seed'])
            old = original.signed_read(ctx['base']['root'] / 'episodes' / f'{baseline_id}.json', ctx['base'])
            compared = compare_original_metrics(metric, old)
            if metric['sample_distributions'] != old['sample_distributions']:
                raise AssertionError('original sample distributions not reproduced')
            if metric['frozen_parameter_hash'] != old['frozen_parameter_hash']:
                raise AssertionError('original policy parameters differ')
        else:
            metric['policy_input_cutoff'] = 'CQI=t-1; frozen DQI history200; analytic theta from latest update u-1'
        write(ctx, output, dict(**metric, task=task, variant=variant,
            compared_original_fields=compared, source_signature=ctx['base']['signature'],
            theta_source='original_frozen_neural' if task['variant_id'] == 'P0' else 'analytic_known_parameter_markov',
            development_evidence=True, independent_confirmation=False, neural_training_tasks=0,
            runtime=runtime_metadata(ctx['base']), theta_skill=theta_skill(tr, 500, variant['update_slots'])))
        completed += 1; elapsed.append(metric['wall_seconds'])
        message = f'{completed}/54 {task["task_id"]} {metric["wall_seconds"]:.2f}s'
        print(message, flush=True)
        with (ctx['root'] / 'run.log').open('a', encoding='utf-8') as f:
            f.write(message + '\n')
    original.verify_files(frozen['prepared_files']); check(ctx)
    report(ctx)
    result = verify(ctx)
    progress(ctx, 'completed', 54)
    return result


def episode_frame(ctx):
    rows = []
    for task in tasks(ctx['config']):
        row = read(ctx, ctx['root'] / 'episodes' / f'{task["task_id"]}.json')
        if row['task'] != task:
            raise ValueError('task identity mismatch')
        row = {**row,
               'underlay_goodput_mbps': row['underlay_served_bits'] / (row['scored_slots']*.001*1e6),
               'overlay_goodput_mbps': row['overlay_served_bits'] / (row['scored_slots']*.001*1e6),
               'contention_loss_fraction': row['contention_lost_count']/row['attempted_count']
                   if row['attempted_count'] else None}
        rows.append({**task, **{k: row[k] for k in METRICS},
                     'original_fields_matched': len(row['compared_original_fields']),
                     'evaluation_parameters_frozen': row['evaluation_parameters_frozen'],
                     'brier': row['theta_skill']['brier'],
                     'prediction_accuracy': row['theta_skill']['accuracy'],
                     'wall_seconds': row['wall_seconds']})
    return pd.DataFrame(rows)


def report(ctx):
    df = episode_frame(ctx)
    tables = ctx['root'] / 'tables'; tables.mkdir(parents=True, exist_ok=True)
    df.to_csv(tables / 'episode_metrics.csv', index=False)
    # skipna=False preserves any undefined conditional rate; never turn no exposure into zero.
    summary = df.groupby(['condition_id', 'variant_id'])[METRICS].agg(lambda s: s.mean(skipna=False)).reset_index()
    summary.to_csv(tables / 'condition_summary.csv', index=False)
    paired = []
    for cid in ctx['config']['condition_ids']:
        for treatment, control in [('P1', 'P0'), ('P2', 'P1'), ('P2', 'P0')]:
            a = df[(df.condition_id == cid) & (df.variant_id == treatment)].set_index(['policy_seed', 'evaluation_seed'])
            b = df[(df.condition_id == cid) & (df.variant_id == control)].set_index(['policy_seed', 'evaluation_seed'])
            for m in METRICS:
                delta = a[m] - b[m]
                paired.append(dict(condition_id=cid, treatment=treatment, control=control,
                    metric=m, paired_mean_delta=delta.mean(skipna=False), paired_cases=len(delta),
                    min_case_delta=delta.min(skipna=False), max_case_delta=delta.max(skipna=False)))
    pd.DataFrame(paired).to_csv(tables / 'paired_changes.csv', index=False)
    df.groupby(['condition_id', 'variant_id', 'policy_seed'])[METRICS].agg(
        lambda s: s.mean(skipna=False)).to_csv(tables / 'policy_seed_summary.csv')
    lines = ['# 预测器背景与更新周期机制pilot', '',
        '54个完整episode；同一组冻结D策略seed1/3/5与开发trace860101/860113/860125。',
        'P0原神经预测；P1已知Markov参数的因果一步预测、10ms更新；P2同预测、1ms更新。',
        'P1/P2不是已修复神经网络的最终证据。当前真实占用仅用于离线评分，不进入当前动作预测。', '',
        '| 条件 | 变体 | Goodput Mbps | PLR | PU访问违规 | PU活跃超限 | UL活跃条件超限 | UL次数 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for _, r in summary.iterrows():
        risk = 'NA' if pd.isna(r.underlay_active_interference_rate) else f'{r.underlay_active_interference_rate * 100:.2f}%'
        lines.append(f'| {r.condition_id} | {r.variant_id} | {r.goodput_mbps:.2f} | {r.plr*100:.2f}% | '
                     f'{r.pu_access_rate*100:.2f}% | {r.pu_active_interference_rate*100:.2f}% | {risk} | '
                     f'{r.underlay_transmissions:.1f} |')
    lines += ['', '宏平均：每条件3个政策seed × 3条trace。配对差异见tables/paired_changes.csv。',
        '仅3个独立训练seed与3条trace，结果为开发诊断，不用于总体鲁棒性保证或独立确认。',
        '未改变κ2、功率门槛0.2、OL/UL θ硬门槛、DQI、CQI缩放、负载或物理服务模型。',
        'θ调度次数见theta_skill.csv：1ms比10ms调度次数增加10倍，不等于实测推理/通信成本增加10倍。',
        '目标为PLR约16.07%、PU访问违规≤1%；PU活跃超限与UL暴露继续另报。',
        '原冻结文件只读保留；P0必须复现原正式episode所有既有数值计数与样本分布。']
    path = ctx['root'] / 'report.md'; path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    outputs = {str(p): file_hash(p) for p in [path, *tables.glob('*.csv')]}
    return write(ctx, ctx['root'] / 'analysis_manifest.json', dict(passed=True, episodes=54,
        outputs=outputs, independent_confirmation=False, training_tasks=0))


def verify(ctx):
    frozen = read(ctx, ctx['root'] / 'pilot_protocol_frozen.json')
    original.verify_files(frozen['prepared_files'])
    analysis = read(ctx, ctx['root'] / 'analysis_manifest.json')
    original.verify_files(analysis['outputs'])
    df = episode_frame(ctx)
    if (len(df) != 54 or df.task_id.nunique() != 54 or not df.evaluation_parameters_frozen.all()
            or not (df[df.variant_id == 'P0'].original_fields_matched >= 20).all()):
        raise AssertionError('pilot coverage/frozen replay failed')
    # Recalculate summaries from signed episodes, rather than trusting a generated table.
    expected = df.groupby(['condition_id', 'variant_id'])[METRICS].agg(lambda s: s.mean(skipna=False))
    observed = pd.read_csv(ctx['root'] / 'tables/condition_summary.csv').set_index(['condition_id', 'variant_id'])
    np.testing.assert_allclose(observed.loc[expected.index, METRICS], expected, rtol=1e-10, atol=1e-10, equal_nan=True)
    check(ctx)
    return write(ctx, ctx['root'] / 'verification.json', dict(passed=True, episodes=54,
        baseline_replayed_episodes=18, training_tasks=0, protected_files_unchanged=len(ctx['protected']),
        independent_confirmation=False, numerical_integrity_is_not_performance_success=True))
