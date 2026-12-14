"""Isolated 150-episode fixed-margin ablation, with signed parent replays."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from copy import deepcopy
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np
import pandas as pd

from cvn_rl.experiments.vt_pu_current_figures_v1 import engine as parent
from cvn_rl.experiments.vt_pu_reference120_extension_v1.core import compare_replay
from cvn_rl.experiments.vt_pu_joint_protection_pilot_v1.environment import trace_with_cap
from cvn_rl.experiments.vt_pu_joint_protection_pilot_v1.protection import effective_report_age
from cvn_rl.simulation.revision_physics_spec import read_json, file_hash, digest, array_hash
from .core import fixed_bundle, FIXED_KAPPA, CAP_KEYS

ROOT = parent.ROOT
CONFIG = ROOT / 'configs/r2_r02c01_r05c03_vt_pu_fixed_margin_joint_v1.json'
CONTRACT = parent.DOC / 'design/fixed_margin_joint_contract_20261104.md'
METRICS = ['goodput_mbps', 'per_vt_goodput_mbps', 'plr', 'pu_access_rate',
           'pu_active_interference_rate', 'underlay_transmissions', 'overlay_transmissions',
           'underlay_goodput_mbps', 'overlay_goodput_mbps',
           'admission_ul_backlog_feasible_fraction']


def context():
    previous = parent.context('full25')
    frozen = parent.read(previous, previous['root'] / 'protocol_frozen.json')
    analysis = parent.read(previous, previous['root'] / 'analysis_manifest.json')
    verified = parent.read(previous, previous['root'] / 'verification.json')
    if not verified['passed'] or verified['episodes'] != 1125:
        raise ValueError('Complete signed parent evaluation required')
    c = read_json(CONFIG)
    expected = [dict(point_id=f'joint_{s}_fixed_reference_kappa', source_condition=cid,
                     factor=1, baseline_point_id=f'joint_{s}_x1', speed_kmh=s)
                for s, cid in [(60, 'joint_margin_2'), (120, 'high120_joint_margin_2')]]
    if (c['version'] != 'vt_pu_fixed_margin_joint_v1' or c['fixed_kappa'] != FIXED_KAPPA
        or c['fixed_kappa'] != previous['parameters']['age_margins'][0]
        or c['points'] != expected or c['policy_seeds'] != [1, 3, 5]
        or c['evaluation_seeds'] != list(range(860101, 860126))
        or (c['warmup_slots'], c['scored_slots'], c['service_min_bits'], c['workers'],
            c['bootstrap_seed'], c['bootstrap_draws']) != (500, 5000, 3200, 3, 20261015, 10000)):
        raise ValueError('Authorized fixed-margin design differs')
    protected = {**previous['protected'], **previous['sources'],
                 **frozen['prepared_files'], **analysis['outputs']}
    for name in ['protocol_frozen.json', 'analysis_manifest.json', 'verification.json', 'pilot.json']:
        path = previous['root'] / name
        protected[str(path)] = file_hash(path)
    for path in sorted((previous['root'] / 'episodes').glob('*.json')):
        protected[str(path)] = file_hash(path)
    replay_source = ROOT / 'src/cvn_rl/experiments/vt_pu_reference120_extension_v1/core.py'
    sources = {str(path): file_hash(path) for path in [CONFIG, CONTRACT, replay_source,
        ROOT / 'scripts/vt_pu_fixed_margin_joint_v1.py',
        ROOT / 'tests/test_vt_pu_fixed_margin_joint_v1.py',
        *sorted(Path(__file__).parent.glob('*.py'))]}
    config = deepcopy(previous['config'])
    config.update(c)
    root = ROOT / c['output_root'] / 'full25'
    if root != ROOT / 'results/revision_round2/r2_r02c01_r05c03_vt_pu_fixed_margin_joint_v1/full25':
        raise ValueError('Dedicated output root required')
    ctx = {**previous, 'figure_parent': previous, 'config': config, 'root': root,
           'sources': sources, 'protected': protected}
    ctx['signature'] = digest(dict(config=config, sources=sources, protected=protected,
        parent_signature=previous['signature'], purpose='Fixed reference margin in Joint; no training'))
    parent.check(ctx)
    return ctx


def fixed_case(ctx, point, seed):
    age_bundle, trace, old_margins = parent.case(ctx, point, seed)
    b, margins = fixed_bundle(age_bundle, ctx['config']['fixed_kappa'], ctx['parameters']['p_max_mw'])
    a = age_bundle.arrays
    for key in set(a) - CAP_KEYS:
        if b.arrays[key] is not a[key]:
            raise AssertionError(f'Unexpected non-cap replacement: {key}')
    fixed_trace = trace_with_cap(trace, b)
    trace_keys = [key for key, value in vars(trace).items()
                  if isinstance(value, np.ndarray) and key not in ['power_cap', 'transmit_power_cap_mw']]
    for key in trace_keys:
        if getattr(fixed_trace, key) is not getattr(trace, key):
            raise AssertionError(f'Unexpected guidance change: {key}')
    start = ctx['config']['warmup_slots']
    age = effective_report_age(a, b.slots)[start:]
    if age.min() != 100 or age.max() != 199:
        raise AssertionError('Joint scored report age must be 100--199 ms')
    if not np.all(old_margins[start:] == ctx['parameters']['age_margins'][1]):
        raise AssertionError('Parent Joint age margin differs')
    expected = np.minimum(ctx['parameters']['p_max_mw'], a['pu_tolerance_mw'][:, None, :] /
                          (ctx['config']['fixed_kappa'] * a['gain_pu_estimated']))
    np.testing.assert_array_equal(b.arrays['cap_mw'], expected)
    audit = dict(source_condition=point['source_condition'], evaluation_seed=seed,
        old_physical_hash=age_bundle.physical_hash(), fixed_physical_hash=b.physical_hash(),
        non_cap_array_hash=array_hash({k: a[k] for k in sorted(set(a) - CAP_KEYS)}),
        unchanged_guidance_hash=array_hash({k: getattr(trace, k) for k in trace_keys}),
        true_vt_pu_gain_hash=array_hash({'gain_pu_true': a['gain_pu_true']}),
        estimated_vt_pu_gain_hash=array_hash({'gain_pu_estimated': a['gain_pu_estimated']}),
        only_cap_arrays_replaced=True, only_cap_trace_fields_replaced=True,
        scored_report_age_min_ms=float(age.min()), scored_report_age_max_ms=float(age.max()),
        parent_scored_kappa=float(old_margins[start]), fixed_kappa=float(margins[start]),
        fixed_during_warmup=True)
    return b, fixed_trace, margins, audit


def prepare(ctx):
    marker = ctx['root'] / 'protocol_frozen.json'
    if marker.exists():
        result = parent.read(ctx, marker)
        parent.original.verify_files(result['prepared_files'])
        return result
    if not parent.read(ctx, ctx['root'] / 'validation.json')['passed']:
        raise ValueError('Behavior validation required')
    previous = ctx['figure_parent']
    policies = parent.read(previous, previous['root'] / 'retained_policies.json')
    parent.write(ctx, ctx['root'] / 'retained_policies.json', dict(policies=policies['policies'],
        parent_signature=previous['signature'], original_calibration_parameter_hash=ctx['parameters']['parameter_hash'],
        fixed_kappa=ctx['config']['fixed_kappa'], new_training_tasks=0))
    rows = parent.tasks(ctx)
    if len(rows) != 150:
        raise ValueError('Expected exactly 150 new formal episodes')
    pd.DataFrame(rows).to_csv(ctx['root'] / 'tasks.csv', index=False)
    pairings = []
    for task in rows:
        point = next(p for p in ctx['config']['points'] if p['point_id'] == task['point_id'])
        path = previous['root'] / 'episodes' / (
            f'{point["baseline_point_id"]}_e{task["evaluation_seed"]}_p{task["policy_seed"]}.json')
        old = parent.read(previous, path)
        if not old['evaluation_parameters_frozen']:
            raise ValueError('Parent learned during evaluation')
        pairings.append(dict(task_id=task['task_id'], parent_episode=str(path),
                             parent_episode_sha256=file_hash(path)))
    parent.write(ctx, ctx['root'] / 'paired_parent_index.json', dict(pairs=pairings, reused_parent_records=150))
    prepared = {str(ctx['root'] / name): file_hash(ctx['root'] / name)
                for name in ['validation.json', 'retained_policies.json', 'tasks.csv', 'paired_parent_index.json']}
    parent.check(ctx)
    return parent.write(ctx, marker, dict(episodes=150, new_training_tasks=0, policies=3, evaluation_traces=25,
        config=ctx['config'], sources=ctx['sources'], protected_files=ctx['protected'], prepared_files=prepared,
        parent_signature=previous['signature'], reused_parent_records=150,
        intervention='Fixed full-precision reference kappa throughout warmup and scoring; recompute cap before Pmax clipping',
        limitations='Reused development pool; frozen policies trained with original rules; Joint is multifactor, not delay-only; not a comparison to all fixed margins'))


def save_fixed_episode(ctx, agent, task):
    path = ctx['root'] / 'episodes' / f'{task["task_id"]}.json'
    if path.exists():
        old = parent.read(ctx, path)
        if old['task'] != task or old['fixed_kappa'] != FIXED_KAPPA:
            raise ValueError('Resume episode identity differs')
        return False
    point = next(p for p in ctx['config']['points'] if p['point_id'] == task['point_id'])
    b, trace, margins, audit = fixed_case(ctx, point, task['evaluation_seed'])
    result = parent.service.evaluate_episode(ctx, agent, b, trace, margins, 'service_3200b')
    previous = ctx['figure_parent']
    baseline_path = previous['root'] / 'episodes' / (
        f'{point["baseline_point_id"]}_e{task["evaluation_seed"]}_p{task["policy_seed"]}.json')
    baseline = parent.read(previous, baseline_path)
    if result['frozen_parameter_hash'] != baseline['frozen_parameter_hash']:
        raise AssertionError('Paired policy weights differ')
    parent.write(ctx, path, {**result, 'task': task, 'source_condition': point['source_condition'],
        'effective_margin_min': float(margins.min()), 'effective_margin_max': float(margins.max()),
        'fixed_kappa': FIXED_KAPPA, 'case_audit': audit, 'independent_confirmation': False,
        'paired_parent_episode': str(baseline_path), 'paired_parent_sha256': file_hash(baseline_path)})
    line = f'p{task["policy_seed"]} {task["task_id"]} {result["wall_seconds"]:.2f}s'
    with (ctx['root'] / f'worker_p{task["policy_seed"]}.log').open('a', encoding='utf-8') as f:
        f.write(line + '\n')
    print(line, flush=True)
    return True


def worker(args):
    ctx, policy_seed, pilot_mode = args
    agent = parent.upstream.load_reference(ctx['parent'], policy_seed, False)
    if pilot_mode:
        for point in ctx['config']['points']:
            destination = ctx['root'] / 'pilot' / f'replay_{point["baseline_point_id"]}_p{policy_seed}.json'
            if destination.exists():
                parent.read(ctx, destination)
                continue
            b, trace, margins = parent.case(ctx, point, ctx['seeds'][0])
            result = parent.service.evaluate_episode(ctx, agent, b, trace, margins, 'service_3200b')
            old_path = ctx['figure_parent']['root'] / 'episodes' / (
                f'{point["baseline_point_id"]}_e{ctx["seeds"][0]}_p{policy_seed}.json')
            old = parent.read(ctx['figure_parent'], old_path)
            matched = compare_replay(old, result)
            if matched < 80:
                raise AssertionError('Too few parent fields replayed')
            parent.write(ctx, destination, dict(passed=True, policy_seed=policy_seed,
                baseline_point_id=point['baseline_point_id'], parent_episode_sha256=file_hash(old_path),
                matched_numeric_fields=matched, **result))
            print(f'REPLAY {point["baseline_point_id"]} p{policy_seed}: {matched} fields and all trajectories match', flush=True)
    rows = [t for t in parent.tasks(ctx) if t['policy_seed'] == policy_seed
            and (not pilot_mode or t['evaluation_seed'] == ctx['seeds'][0])]
    count = 0
    for task in rows:
        count += int(save_fixed_episode(ctx, agent, task))
        completed = sum((ctx['root'] / 'episodes' / f'{t["task_id"]}.json').exists()
                        for t in parent.tasks(ctx) if t['policy_seed'] == policy_seed)
        parent.write_json(ctx['root'] / f'progress_p{policy_seed}.json',
            dict(policy_seed=policy_seed, completed=completed, total=50, current=task['task_id']))
    return dict(policy_seed=policy_seed, new_formal_episodes=count)


def pool(ctx, pilot_mode):
    started = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=3, mp_context=mp.get_context('spawn')) as executor:
        pending = {executor.submit(worker, (ctx, s, pilot_mode)) for s in ctx['config']['policy_seeds']}
        while pending:
            done, pending = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
            for future in done:
                results.append(future.result())
            count = len(list((ctx['root'] / 'episodes').glob('*.json')))
            parent.progress(ctx, 'pilot' if pilot_mode else 'running', count,
                            elapsed_seconds=time.perf_counter() - started)
    return results


def pilot(ctx):
    prepare(ctx)
    marker = ctx['root'] / 'pilot.json'
    if marker.exists():
        return parent.read(ctx, marker)
    results = pool(ctx, True)
    parent.check(ctx)
    return parent.write(ctx, marker, dict(passed=True, parent_replays=6,
        new_fixed_pilot_episodes=6, pilot_episodes_included_in_150=True, worker_results=results))


def paired_data(ctx, fixed):
    rows = []
    for task in parent.tasks(ctx):
        point = next(p for p in ctx['config']['points'] if p['point_id'] == task['point_id'])
        path = ctx['root'] / 'episodes' / f'{task["task_id"]}.json'
        new = parent.read(ctx, path)
        old_path = Path(new['paired_parent_episode'])
        old = parent.read(ctx['figure_parent'], old_path)
        if file_hash(old_path) != new['paired_parent_sha256']:
            raise AssertionError('Paired parent record changed')
        if old['physical_hash'] != new['case_audit']['old_physical_hash']:
            raise AssertionError('Parent physics identity mismatch')
        if old['frozen_parameter_hash'] != new['frozen_parameter_hash']:
            raise AssertionError('Paired policy differs')
        rows.append({**task, 'baseline_point_id': point['baseline_point_id'],
            **{k: v for k, v in old.items() if isinstance(v, (float, int)) or v is None}})
    baseline = pd.DataFrame(rows)
    keys = ['point_id', 'policy_seed', 'evaluation_seed']
    if fixed.set_index(keys).index.has_duplicates or baseline.set_index(keys).index.has_duplicates:
        raise AssertionError('Duplicate pairs')
    if set(map(tuple, fixed[keys].to_numpy())) != set(map(tuple, baseline[keys].to_numpy())):
        raise AssertionError('Missing pairs')
    return baseline


def report(ctx):
    parent.report(ctx)
    fixed = parent.frame(ctx)
    baseline = paired_data(ctx, fixed)
    folder = ctx['root'] / 'tables'
    baseline.to_csv(folder / 'paired_age_binned_episode_metrics.csv', index=False)
    rng = np.random.default_rng(ctx['config']['bootstrap_seed'])
    draws = rng.integers(0, 3, (ctx['config']['bootstrap_draws'], 3))
    summary, comparisons, deltas = [], [], []
    for point in ctx['config']['points']:
        pid = point['point_id']
        f = fixed[fixed.point_id == pid].sort_values(['policy_seed', 'evaluation_seed'])
        b = baseline[baseline.point_id == pid].sort_values(['policy_seed', 'evaluation_seed'])
        matrix = lambda frame, m: frame.pivot(index='policy_seed', columns='evaluation_seed', values=m).reindex(
            index=[1, 3, 5], columns=ctx['seeds']).to_numpy(dtype=float)
        for mode, frame in [('fixed_reference', f), ('age_binned', b)]:
            record = dict(speed_kmh=point['speed_kmh'], margin_rule=mode, episodes=len(frame),
                **{m: float(frame[m].mean(skipna=False)) for m in METRICS})
            for key in ['ul_interference_count', 'ul_active_channel_slots', 'ol_interference_count', 'busy_channel_slots']:
                record[key + '_sum'] = int(frame[key].sum())
            den = frame.ul_active_channel_slots.sum()
            record['pooled_ul_active_risk'] = float(frame.ul_interference_count.sum() / den) if den else None
            record['mean_scored_margin'] = float(frame.mean_margin.mean())
            summary.append(record)
        keys = ['policy_seed', 'evaluation_seed']
        difference = f.set_index(keys)[METRICS] - b.set_index(keys)[METRICS]
        for idx, row in difference.iterrows():
            deltas.append(dict(speed_kmh=point['speed_kmh'], policy_seed=idx[0], evaluation_seed=idx[1],
                               **{m + '_fixed_minus_age': row[m] for m in METRICS}))
        for metric in METRICS:
            x, y = matrix(f, metric), matrix(b, metric)
            result = parent.summarize(x - y, draws)
            comparisons.append(dict(speed_kmh=point['speed_kmh'], metric=metric,
                contrast='fixed_reference minus age_binned', fixed_mean=float(x.mean()), age_mean=float(y.mean()),
                **result, estimand='paired episode-macro difference; whole-training-seed bootstrap'))
        fn, fd = matrix(f, 'ul_interference_count'), matrix(f, 'ul_active_channel_slots')
        bn, bd = matrix(b, 'ul_interference_count'), matrix(b, 'ul_active_channel_slots')
        pooled = lambda n, d: float(n.sum() / d.sum()) if d.sum() else np.nan
        fm, bm = pooled(fn, fd), pooled(bn, bd)
        fden, bden = fd[draws].sum(axis=(1, 2)), bd[draws].sum(axis=(1, 2))
        valid = (fden > 0) & (bden > 0)
        boot = fn[draws].sum(axis=(1, 2))[valid] / fden[valid] - bn[draws].sum(axis=(1, 2))[valid] / bden[valid]
        low, high = np.quantile(boot, [.025, .975]) if len(boot) else [np.nan, np.nan]
        comparisons.append(dict(speed_kmh=point['speed_kmh'], metric='pooled_ul_active_risk',
            contrast='fixed_reference minus age_binned', fixed_mean=fm, age_mean=bm, mean=fm-bm,
            low=float(low), high=float(high), estimand='difference of pooled ratios; shared whole-training-seed draws'))
    pd.DataFrame(summary).to_csv(folder / 'comparison_summary.csv', index=False)
    pd.DataFrame(comparisons).to_csv(folder / 'paired_statistics.csv', index=False)
    pd.DataFrame(deltas).to_csv(folder / 'paired_episode_deltas.csv', index=False)
    for speed in [60, 120]:
        for s in summary:
            if s['speed_kmh'] == speed:
                np.testing.assert_allclose(s['goodput_mbps'], s['underlay_goodput_mbps'] + s['overlay_goodput_mbps'], atol=1e-10)
    lines = ['# Fixed reference margin versus age-binned protection in Joint', '',
        '150 new frozen-policy episodes; 150 paired parent records reused. New training: 0.', '',
        '| Speed | Rule | Per-VT goodput Mbps | PLR % | PU-active exceedance % | Pooled active-UL exceedance % | UL TX / 5 s | UL goodput Mbps | OL goodput Mbps |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for s in summary:
        risk = 'NA' if s['pooled_ul_active_risk'] is None else f"{100*s['pooled_ul_active_risk']:.4f}"
        lines.append(f"| {s['speed_kmh']} | {s['margin_rule']} | {s['per_vt_goodput_mbps']:.4f} | {100*s['plr']:.4f} | {100*s['pu_active_interference_rate']:.4f} | {risk} | {s['underlay_transmissions']:.2f} | {s['underlay_goodput_mbps']:.4f} | {s['overlay_goodput_mbps']:.4f} |")
    lines += ['', 'Fixed kappa: 11.859232487307075 during warmup and scoring. Parent scored Joint kappa: 38.326860638566.',
        'Weights, normalization, physical truth, estimates, traffic, guidance, OL review, service admission and coordination are unchanged.',
        'PU-active risk is an episode macro mean. UL conditional risk is the pooled event/exposure ratio; no-exposure is NA.',
        'The paired intervals use 3 training seeds and a fixed reused 25-trace development pool; they are not independent confirmation.',
        'This ablation tests removal of stronger age-bin protection in Joint. It does not isolate CAM delay or prove superiority over all fixed margins.',
        'A goodput benefit or loss is measured rather than assumed. No manuscript or old figure has been edited.', '']
    review = ctx['root'] / 'RESULTS_REVIEW.md'
    review.write_text('\n'.join(lines), encoding='utf-8')
    outputs = {str(path): file_hash(path) for path in sorted(folder.glob('*.csv'))}
    outputs[str(review)] = file_hash(review)
    return parent.write(ctx, ctx['root'] / 'analysis_manifest.json', dict(passed=True, episodes=150,
        reused_parent_records=150, new_training_tasks=0, outputs=outputs,
        conditional_risk_estimand='pooled UL active exposures',
        interval_scope='paired whole-training-seed bootstrap; fixed reused 25-trace pool; only 3 training seeds',
        visual_qa_completed=False, figures_generated=False))


def verify(ctx):
    parent.verify(ctx)
    frame = parent.frame(ctx)
    for task in parent.tasks(ctx):
        result = parent.read(ctx, ctx['root'] / 'episodes' / f'{task["task_id"]}.json')
        if result['fixed_kappa'] != FIXED_KAPPA or result['effective_margin_min'] != FIXED_KAPPA or result['effective_margin_max'] != FIXED_KAPPA:
            raise AssertionError('Nonconstant margin')
        if not result['case_audit']['only_cap_arrays_replaced'] or not result['case_audit']['only_cap_trace_fields_replaced']:
            raise AssertionError('Paired input audit failed')
    paired_data(ctx, frame)
    for seed in [1, 3, 5]:
        for point in ctx['config']['points']:
            replay = parent.read(ctx, ctx['root'] / 'pilot' / f'replay_{point["baseline_point_id"]}_p{seed}.json')
            if not replay['passed']:
                raise AssertionError('Parent replay failed')
    if len(frame) != 150 or set(frame.source_condition) != {'joint_margin_2', 'high120_joint_margin_2'}:
        raise AssertionError('Formal matrix incomplete')
    parent.check(ctx)
    return parent.write(ctx, ctx['root'] / 'verification.json', dict(passed=True, episodes=150,
        reused_parent_records=150, new_training_tasks=0, policies=3, evaluation_traces=25,
        parent_trajectory_replays=6, paired_input_checks=150, fixed_kappa=FIXED_KAPPA,
        protected_files_unchanged=len(ctx['protected']), independent_confirmation=False,
        scientific_conclusion='See paired results; integrity is not a performance guarantee'))


def evaluate(ctx):
    prepare(ctx)
    if not parent.read(ctx, ctx['root'] / 'pilot.json')['passed']:
        raise ValueError('Parent replay pilot required')
    parent.progress(ctx, 'running', len(list((ctx['root'] / 'episodes').glob('*.json'))))
    pool(ctx, False)
    parent.check(ctx)
    report(ctx)
    result = verify(ctx)
    parent.progress(ctx, 'evaluated', 150)
    return result
