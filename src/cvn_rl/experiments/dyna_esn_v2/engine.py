"""Bounded staged controls, immutable provenance, streaming evaluation and resume."""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from cvn_rl.experiments.dyna_esn_v1 import engine as base
from cvn_rl.experiments.dyna_esn_v1.agent import target_max
from cvn_rl.simulation.multi_env import MultiVehicleAccessEnv
from .agent import ControlledDynaESN

ROOT = base.ROOT
CONFIG = ROOT / 'configs/r2c3_dyna_esn_short_controls_v2.json'
DESIGN = ROOT / 'revision_round2/review_comments/action_plans/r2c3_dyna_esn/design'
PHASES = ('readout', 'normalization', 'semantics')


def context():
    cfg = base.read_json(CONFIG)
    original = base.context()
    if original['signature'] != cfg['v1_signature']:
        raise ValueError('v1 source drift')
    base.verify(original, ROOT / original['config']['preflight_root'])
    formal = ROOT / original['config']['result_root']
    if not base.read_json(formal / 'completion.json')['passed']:
        raise ValueError('v1 completed run missing')
    if (cfg['training_seeds'] != [31, 37] or cfg['training_slots'] != 5000
            or cfg['evaluation_at'] != [0, 2500, 5000]
            or cfg['evaluation_trace_seeds'] != [947101, 947103]):
        raise ValueError('unregistered short-control matrix')
    expected = {
        'v1_anchor': dict(phase='readout', project_readouts=True, observation_scaling='sqrt_d', semantic_guard=False),
        'readout_free': dict(phase='readout', project_readouts=False, observation_scaling='sqrt_d', semantic_guard=False),
        'units_only': dict(phase='normalization', project_readouts=False, observation_scaling='units', semantic_guard=False),
        'mask_guard': dict(phase='semantics', project_readouts=False, observation_scaling='sqrt_d', semantic_guard=True)}
    if cfg['variants'] != expected:
        raise ValueError('unregistered control variants')
    paths = [CONFIG, DESIGN / 'experiment_contract_v2_20261018.md',
             DESIGN / 'implementation_plan_v2_20261018.md',
             ROOT / 'scripts/dyna_esn_short_controls_v2.py', ROOT / 'tests/test_dyna_esn_v2.py']
    paths += sorted(Path(__file__).parent.glob('*.py'))
    originals = {str(p.relative_to(ROOT)).replace('\\', '/'): base.sha(p)
                 for p in sorted(formal.rglob('*')) if p.is_file()}
    sources = {**original['sources'], **originals,
               **{str(p.relative_to(ROOT)).replace('\\', '/'): base.sha(p) for p in paths}}
    signature = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    return dict(config=cfg, base_settings=original['config']['settings'], cases=original['cases'],
                sources=sources, signature=signature, original_result_hashes=originals)


def agent_for(ctx, env, seed, variant):
    settings = {**ctx['base_settings'], **ctx['config']['variants'][variant]}
    return ControlledDynaESN(env.trace.num_channels, env.trace.num_vehicles, seed,
                             env.state_features, settings, env.action_mask_thresholds)


def validate_output_roots(ctx, root, preflight_root):
    """Reject a bad override BEFORE a lock/progress write can touch v1."""
    root, preflight_root = Path(root).resolve(), Path(preflight_root).resolve()
    if root == preflight_root or root in preflight_root.parents or preflight_root in root.parents:
        raise ValueError('training and preflight outputs must be separate nonoverlapping directories')
    old = base.read_json(base.CONFIG)
    protected = [(ROOT / old[key]).resolve() for key in ('result_root', 'preflight_root', 'historical_run')]
    for target in (root, preflight_root):
        for directory in protected:
            if target == directory or target in directory.parents or directory in target.parents:
                raise ValueError('output override overlaps protected v1/historical artifacts')
        if any(target == (ROOT / key).resolve() or target in (ROOT / key).resolve().parents for key in ctx['sources']):
            raise ValueError('output override contains frozen source/artifacts')


def collect(env, agent, slots):
    obs, infos = env._observations(), env.agent_infos()
    for _ in range(slots):
        actions = agent.select_actions(obs, infos)
        if any(not info['action_mask'][action] for info, action in zip(infos, actions)):
            raise AssertionError('invalid training action')
        obs, rewards, done, _ = env.step(actions)
        infos = env.agent_infos()
        agent.observe(actions, rewards, obs, done, infos)


class Means:
    def __init__(self):
        self.sums, self.counts = {}, {}

    def add(self, key, values):
        x = np.asarray(values, dtype=float).reshape(-1)
        if not np.all(np.isfinite(x)):
            raise FloatingPointError(f'nonfinite probe: {key}')
        self.sums[key] = self.sums.get(key, 0.) + float(x.sum())
        self.counts[key] = self.counts.get(key, 0) + x.size

    def result(self):
        return {key: total / self.counts[key] if self.counts[key] else None for key, total in self.sums.items()}


def evaluate(agent, case, traces, warmup, stride=10):
    snapshot, runtime, weights = agent.snapshot(), agent.runtime_hash(), agent.parameter_hash()
    rows, pooled = [], base.Counts()
    norms = {key: float(np.linalg.norm(w, 2)) for key, w in (
        ('q_input_norm', agent.win), ('q_recurrent_norm', agent.wrec),
        ('q_output_norm', agent.wq), ('model_output_norm', agent.we))}
    try:
        agent.eval_mode = True
        for tr in traces:
            env = MultiVehicleAccessEnv(tr, case)
            obs, infos = env.reset()
            agent.reset_episode()
            he = np.zeros_like(agent.he)
            counts, stats = base.Counts(), Means()
            tally = dict(probe_samples=0, numerical=0, semantic=0, accepted=0,
                         numerical_feasible=0, numerical_collapsed=0, numerical_wrong=0,
                         accepted_feasible=0, accepted_collapsed=0, accepted_wrong=0)
            requests = np.zeros(tr.num_channels, dtype=int)
            initial_inventory = None
            for t in range(tr.slots):
                if t == warmup:
                    initial_inventory = (sum(len(q) for q in env.queues)
                                         - int(env._arrivals_this_slot.sum()) + int(env._drops_this_slot.sum()))
                z = agent.codec.encode(obs)
                actions = agent.select_actions(obs, infos)
                if any(not info['action_mask'][action] for info, action in zip(infos, actions)):
                    raise AssertionError('invalid evaluation action')
                # Teacher-force only the executed local history; never fit here.
                he = np.tanh(np.concatenate([z, np.eye(agent.actions)[actions]], axis=1) @ agent.ein.T + he @ agent.erec.T)
                next_obs, reward, done, record = env.step(actions)
                next_infos = env.agent_infos()
                if t >= warmup:
                    counts.add(record)
                    pooled.add(record)
                    active = np.asarray(record['attempted'], dtype=bool)
                    np.add.at(requests, np.asarray(record['channels'])[active], 1)
                    if (t - warmup) % stride == 0:
                        raw = he @ agent.we.T
                        prediction = raw.copy()
                        prediction[:, :agent.d] = agent.codec.project_prediction(raw[:, :agent.d], obs)
                        prediction[:, -1] = np.clip(raw[:, -1], -1, 1)
                        next_z = agent.codec.encode(next_obs)
                        labels = np.column_stack([next_z, reward / agent.settings['reward_scale']])
                        real_mask = np.stack([i['action_mask'] for i in next_infos])
                        error, numerical, semantic, accepted, pred_mask = agent.classify(prediction, labels, real_mask)
                        feasible, collapsed = real_mask[:, 1:].any(axis=1), ~pred_mask[:, 1:].any(axis=1)
                        tally['probe_samples'] += agent.n
                        for key, values in dict(numerical=numerical, semantic=semantic, accepted=accepted,
                            numerical_feasible=numerical & feasible, numerical_collapsed=numerical & feasible & collapsed,
                            numerical_wrong=numerical & ~semantic, accepted_feasible=accepted & feasible,
                            accepted_collapsed=accepted & feasible & collapsed, accepted_wrong=accepted & ~semantic).items():
                            tally[key] += int(values.sum())
                        next_h = np.tanh(next_z @ agent.win.T + agent.hq @ agent.wrec.T)
                        real_y = target_max(agent.target, next_h, real_mask, labels[:, -1], np.full(agent.n, done), agent.settings['gamma'])
                        q = agent.hq @ agent.wq.T
                        hnorm, enorm = np.linalg.norm(agent.hq, axis=1), np.linalg.norm(he, axis=1)
                        stats.add('model_error_canonical_mean', error)
                        stats.add('q_hidden_norm_mean', hnorm)
                        stats.add('real_td_abs_error_mean', np.abs(q[np.arange(agent.n), actions] - real_y))
                        stats.add('q_target_outside_old_cap_fraction', np.abs(real_y) > agent.settings['q_output_norm'] * hnorm + 1e-12)
                        stats.add('q_target_outside_current_norm_fraction', np.abs(real_y) > norms['q_output_norm'] * hnorm + 1e-12)
                        stats.add('model_target_outside_old_cap_fraction', np.linalg.norm(labels, axis=1) > agent.settings['model_output_norm'] * enorm + 1e-12)
                        stats.add('model_target_outside_current_norm_fraction', np.linalg.norm(labels, axis=1) > norms['model_output_norm'] * enorm + 1e-12)
                        cosine = (q @ q.T) / np.maximum(np.linalg.norm(q, axis=1)[:, None] * np.linalg.norm(q, axis=1)[None, :], 1e-15)
                        stats.add('cross_vehicle_q_cosine_mean', cosine[np.triu_indices(agent.n, 1)])
                obs, infos = next_obs, next_infos
            final_inventory = sum(len(q) for q in env.queues)
            if initial_inventory + counts.values['generated_packets'] - counts.values['dropped_packets'] - counts.values['completed_packets'] != final_inventory:
                raise AssertionError('scored-window packet conservation failed')
            row = dict(**counts.result(agent.n), initial_inventory=initial_inventory, final_inventory=final_inventory,
                       warmup_slots=warmup, trace_seed=tr.seed, trace_hash=tr.trace_hash(), physical_trace_hash=tr.physical_trace_hash(),
                       request_channel_top1_fraction=float(requests.max() / max(requests.sum(), 1)),
                       **tally, stats_sums=stats.sums, stats_counts=stats.counts)
            row['unfinished_packets'] = final_inventory
            rows.append(row)
        if weights != agent.parameter_hash():
            raise AssertionError('evaluation mutated weights')
    finally:
        agent.restore(snapshot)
    if runtime != agent.runtime_hash():
        raise AssertionError('evaluation did not restore full runtime')
    merged = Means()
    for row in rows:
        for key, value in row['stats_sums'].items():
            merged.sums[key] = merged.sums.get(key, 0.) + value
            merged.counts[key] = merged.counts.get(key, 0) + row['stats_counts'][key]
    summary = dict(**pooled.result(agent.n), **merged.result(), **norms,
                   evaluation_runtime_restored=True, evaluation_parameters_frozen=True,
                   request_channel_top1_fraction=float(np.mean([r['request_channel_top1_fraction'] for r in rows])),
                   initial_inventory=sum(r['initial_inventory'] for r in rows),
                   final_inventory=sum(r['final_inventory'] for r in rows),
                   episode_count=len(rows), probe_stride=stride)
    summary['unfinished_packets'] = summary['final_inventory']
    for key in rows[0]:
        if key in ('probe_samples', 'numerical', 'semantic', 'accepted', 'numerical_feasible', 'numerical_collapsed',
                   'numerical_wrong', 'accepted_feasible', 'accepted_collapsed', 'accepted_wrong'):
            summary[key + '_count'] = sum(r[key] for r in rows)
    for label, num, den in (
        ('numerical_acceptance_fraction', 'numerical', 'probe_samples'),
        ('semantic_match_fraction', 'semantic', 'probe_samples'),
        ('accepted_fraction', 'accepted', 'probe_samples'),
        ('numerical_mask_disagreement_fraction', 'numerical_wrong', 'numerical'),
        ('numerical_mask_collapse_fraction', 'numerical_collapsed', 'numerical_feasible'),
        ('accepted_mask_disagreement_fraction', 'accepted_wrong', 'accepted'),
        ('accepted_mask_collapse_fraction', 'accepted_collapsed', 'accepted_feasible')):
        denominator = summary[den + '_count']
        summary[label] = summary[num + '_count'] / denominator if denominator else None
    return summary, rows


def budget(ctx, root, rss):
    limits = ctx['config']['resources']
    if rss.peak / 2**20 > limits['maximum_rss_mib'] or base._tree_size(root) / 2**20 > limits['maximum_run_disk_mib']:
        raise RuntimeError('measured resource budget exceeded; latest block is resumable')


def verify(ctx, root):
    report = base.read_json(root / 'preflight_passed.json')
    if not report['passed'] or report['signature'] != ctx['signature'] or report['sources'] != ctx['sources']:
        raise ValueError('missing/failed preflight or source/result drift; use a new isolated preflight root')
    return report


def preflight(ctx, root):
    if (root / 'preflight_passed.json').exists():
        raise ValueError('preflight already frozen; use verify')
    base.resource_check(ctx)
    started = time.perf_counter()
    base.write_json(root / 'progress.json', dict(stage='tests', state='running'))
    with (root / 'tests.log').open('w', encoding='utf-8') as out:
        code = subprocess.call([sys.executable, '-m', 'pytest', 'tests/test_dyna_esn_v1.py', 'tests/test_dyna_esn_v2.py', '-q'],
                               cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
    if code:
        raise RuntimeError('behavior tests failed; see tests.log')
    probes, initial_hashes, trace_hashes = [], {}, {}
    cfg, pf = ctx['config'], ctx['config']['preflight']
    with base.RSSSampler(cfg['resources']['rss_sample_seconds']) as rss:
        for variant in cfg['variants']:
            for scenario, case in ctx['cases']:
                tr = base.trace(case, pf['seed'], pf['training_slots'], 'v2_preflight_train')
                env = MultiVehicleAccessEnv(tr, case)
                env.reset()
                agent = agent_for(ctx, env, pf['seed'], variant)
                initial_hashes.setdefault(scenario, []).append(agent.parameter_hash())
                trace_hashes.setdefault(scenario, []).append(tr.trace_hash())
                fixed, wq, we = agent.fixed_hash(), agent.wq.copy(), agent.we.copy()
                base.write_json(root / 'progress.json', dict(stage='real_preflight_block', state='running', variant=variant, scenario=scenario,
                                                           completed_probes=len(probes), total_probes=8))
                tick = time.perf_counter()
                collect(env, agent, pf['training_slots'])
                diag = agent.train_block()
                seconds = time.perf_counter() - tick
                if fixed != agent.fixed_hash() or np.array_equal(wq, agent.wq) or np.array_equal(we, agent.we):
                    raise AssertionError('reservoir changed or a readout did not train')
                if (diag['unique_real_transitions'] != 5000 or diag['model_generated_in_block'] != 500000
                        or diag['real_presentations'] != 500000):
                    raise AssertionError('real/model presentation counters incorrect')
                if not agent.settings['project_readouts'] and diag['output_projections']:
                    raise AssertionError('disabled projections still applied')
                if agent.settings['semantic_guard'] and diag['accepted_mask_wrong_count']:
                    raise AssertionError('semantic filter leaked incompatible samples')
                cp = root / f'{variant}_{scenario}.pkl'
                base.save_checkpoint(cp, agent, env, ctx['signature'], seconds)
                fresh = MultiVehicleAccessEnv(tr, case)
                fresh.reset()
                restored, elapsed = base.load_checkpoint(cp, fresh, ctx['signature'])
                if restored.runtime_hash() != agent.runtime_hash() or fresh.t != env.t or elapsed != seconds:
                    raise AssertionError('real checkpoint round trip failed')
                result, episodes = evaluate(agent, case,
                    [base.trace(case, pf['seed'] + 100, pf['evaluation_slots'], 'v2_preflight_eval')], pf['evaluation_warmup_slots'])
                row = dict(variant=variant, scenario=scenario, training_seconds=seconds, diagnostics=diag,
                           evaluation=result, checkpoint_bytes=cp.stat().st_size)
                probes.append(row)
                base.write_json(root / f'{variant}_{scenario}_probe.json', row)
                print(f'[preflight] {variant}/{scenario}: 500 slots x 100 epochs, {seconds:.2f}s, '
                      f'Qnorm={diag["q_output_norm"]:.3f}, modelnorm={diag["model_output_norm"]:.3f}, accepted={diag["accepted_in_block"]}', flush=True)
                del tr, env, fresh, agent, restored
                gc.collect()
                budget(ctx, root, rss)
    if any(len(set(values)) != 1 for values in [*initial_hashes.values(), *trace_hashes.values()]):
        raise AssertionError('unpaired initial parameters or environment')
    if context()['signature'] != ctx['signature']:
        raise ValueError('source/v1 result drift during preflight')
    projected_disk = max(r['checkpoint_bytes'] for r in probes) * 32 / 2**20 + 32
    if projected_disk > cfg['resources']['maximum_run_disk_mib']:
        raise RuntimeError('projected short-run disk exceeds budget')
    result = dict(passed=True, signature=ctx['signature'], sources=ctx['sources'], tests_passed=True,
        v1_signature_unchanged=cfg['v1_signature'], original_result_files_unchanged=len(ctx['original_result_hashes']),
        initial_parameters_paired=True, environment_hashes_paired=True,
        real_training_instances=8, real_training_joint_slots=4000, epochs_per_instance=100,
        short_matrix_started=False, sampled_process_rss_peak_mib=rss.peak / 2**20,
        rss_sample_seconds=cfg['resources']['rss_sample_seconds'], gpu_used=False, vram_peak_mib=None,
        preflight_disk_mib=base._tree_size(root) / 2**20, projected_short_run_disk_mib_with_reserve=projected_disk,
        projected_short_training_seconds=sum(r['training_seconds'] for r in probes) * 20,
        time_estimate_excludes_evaluation=True, estimates_are_not_guarantees=True,
        wall_seconds=time.perf_counter() - started, probes=probes,
        hardware=dict(platform=platform.platform(), numpy=np.__version__),
        direct_historical_append_certified=False)
    base.write_json(root / 'preflight_passed.json', result)
    base.write_json(root / 'progress.json', dict(stage='preflight', state='complete', signature=ctx['signature']))
    return result


def ensure_eval(ctx, directory, agent, case):
    cfg, point = ctx['config'], agent.env_steps
    if point not in cfg['evaluation_at']:
        return
    path = directory / f'evaluation_{point:05d}.json'
    if path.exists():
        saved = base.read_json(path)
        if saved['signature'] != ctx['signature'] or saved['parameter_hash'] != agent.parameter_hash():
            raise ValueError('evaluation belongs to another source/model')
        return
    slots = cfg['evaluation_warmup_slots'] + cfg['evaluation_scored_slots']
    traces = (base.trace(case, seed, slots, 'v2_short_development_eval') for seed in cfg['evaluation_trace_seeds'])
    summary, episodes = evaluate(agent, case, traces, cfg['evaluation_warmup_slots'], cfg['probe_stride'])
    base.write_json(path, dict(signature=ctx['signature'], parameter_hash=agent.parameter_hash(),
                              joint_slots=point, summary=summary, episodes=episodes))


def task_name(variant, scenario, seed):
    return f'{variant}__{scenario}__seed{seed}'


def reconcile_block(directory, agent):
    # The checkpoint atomically commits its last diagnostics. Repair the tiny
    # gap before the separate per-block JSON commit after interruption.
    if agent.last_block_diagnostics is not None:
        path = directory / 'blocks' / f'{agent.blocks:03d}.json'
        if path.exists():
            if base.read_json(path) != agent.last_block_diagnostics:
                raise ValueError('block ledger differs from committed checkpoint')
        else:
            base.write_json(path, agent.last_block_diagnostics)
    if any(int(p.stem) > agent.blocks for p in (directory / 'blocks').glob('*.json')):
        raise ValueError('block ledger is ahead of checkpoint')


METRICS = ['per_vt_goodput_mbps', 'plr', 'pu_access_violation_rate', 'pu_active_violation_rate',
           'contention_loss_rate', 'request_channel_top1_fraction', 'q_output_norm', 'model_output_norm',
           'q_target_outside_old_cap_fraction', 'q_target_outside_current_norm_fraction',
           'model_target_outside_old_cap_fraction', 'model_target_outside_current_norm_fraction',
           'model_error_canonical_mean', 'real_td_abs_error_mean', 'cross_vehicle_q_cosine_mean',
           'numerical_acceptance_fraction', 'accepted_fraction', 'numerical_mask_collapse_fraction',
           'accepted_mask_collapse_fraction', 'accepted_mask_disagreement_fraction']


def summarize(ctx, root):
    curve, blocks, paired = [], [], []
    for variant in ctx['config']['variants']:
        for scenario, _ in ctx['cases']:
            for seed in ctx['config']['training_seeds']:
                directory = root / 'tasks' / task_name(variant, scenario, seed)
                for p in sorted(directory.glob('evaluation_*.json')):
                    row = base.read_json(p)
                    curve.append(dict(variant=variant, scenario=scenario, training_seed=seed,
                                      joint_slots=row['joint_slots'], **row['summary']))
                for p in sorted((directory / 'blocks').glob('*.json')):
                    blocks.append(dict(variant=variant, scenario=scenario, training_seed=seed, **base.read_json(p)))
    lookup = {(r['variant'], r['scenario'], r['training_seed'], r['joint_slots']): r for r in curve}
    for child, parent in [('readout_free', 'v1_anchor'), ('units_only', 'readout_free'), ('mask_guard', 'readout_free')]:
        for scenario, _ in ctx['cases']:
            for seed in ctx['config']['training_seeds']:
                for point in ctx['config']['evaluation_at']:
                    a, b = lookup.get((child, scenario, seed, point)), lookup.get((parent, scenario, seed, point))
                    if a is None or b is None:
                        continue
                    row = dict(comparison=f'{child}-minus-{parent}', scenario=scenario, training_seed=seed, joint_slots=point)
                    for metric in METRICS:
                        row[metric + '_delta'] = a[metric] - b[metric] if a.get(metric) is not None and b.get(metric) is not None else None
                    paired.append(row)
    base.write_csv(root / 'tables/learning_curve.csv', curve)
    base.write_csv(root / 'tables/paired_deltas.csv', paired)
    base.write_csv(root / 'tables/mechanism_summary.csv', blocks)
    return curve


def run(ctx, root, preflight_root, phase='all'):
    verify(ctx, preflight_root)
    base.resource_check(ctx)
    cfg = ctx['config']
    identity = root / 'run_identity.json'
    if identity.exists() and base.read_json(identity)['signature'] != ctx['signature']:
        raise ValueError('run identity differs; preserve it and use a new output root')
    base.write_json(identity, dict(signature=ctx['signature'], sources=ctx['sources'], config=cfg,
                                  base_settings=ctx['base_settings'], original_result_hashes=ctx['original_result_hashes'],
                                  interpretation=cfg['interpretation']))
    variants = [key for key, value in cfg['variants'].items() if phase == 'all' or value['phase'] == phase]
    total = len(variants) * len(ctx['cases']) * len(cfg['training_seeds'])
    completed = 0
    with base.RSSSampler(cfg['resources']['rss_sample_seconds']) as rss:
        for variant in variants:
            for scenario, case in ctx['cases']:
                for seed in cfg['training_seeds']:
                    if context()['signature'] != ctx['signature']:
                        raise ValueError('source or v1 data drift')
                    if variant in ('units_only', 'mask_guard'):
                        parent = root / 'tasks' / task_name('readout_free', scenario, seed) / 'final_metrics.json'
                        if not parent.exists() or base.read_json(parent)['signature'] != ctx['signature']:
                            raise ValueError('finish matching readout_free tasks with --phase readout first')
                    task = task_name(variant, scenario, seed)
                    directory = root / 'tasks' / task
                    directory.mkdir(parents=True, exist_ok=True)
                    final = directory / 'final_metrics.json'
                    if final.exists():
                        if base.read_json(final)['signature'] != ctx['signature']:
                            raise ValueError('completed task source mismatch')
                        completed += 1
                        continue
                    tr = base.trace(case, seed, cfg['training_slots'], 'v2_short_train')
                    env = MultiVehicleAccessEnv(tr, case)
                    env.reset()
                    cp = directory / 'latest.pkl'
                    if cp.exists():
                        agent, elapsed = base.load_checkpoint(cp, env, ctx['signature'])
                        if agent.settings != {**ctx['base_settings'], **cfg['variants'][variant]}:
                            raise ValueError('checkpoint variant mismatch')
                    else:
                        agent, elapsed = agent_for(ctx, env, seed, variant), 0.
                    reconcile_block(directory, agent)
                    fixed = agent.fixed_hash()
                    # Includes the case where a crash occurred after the final
                    # block checkpoint but before its evaluation was committed.
                    while True:
                        if agent.env_steps in cfg['evaluation_at']:
                            base.write_json(root / 'progress.json', dict(stage='evaluation', state='running', phase=phase,
                                task=task, joint_slots=env.t, completed_tasks=completed, total_tasks=total))
                            ensure_eval(ctx, directory, agent, case)
                            budget(ctx, root, rss)
                            summarize(ctx, root)
                        if env.t == tr.slots:
                            break
                        tick = time.perf_counter()
                        collect(env, agent, min(ctx['base_settings']['block_slots'], tr.slots - env.t))
                        diag = agent.train_block()
                        if fixed != agent.fixed_hash() or agent.env_steps != env.t:
                            raise AssertionError('reservoir/timing invariant failed')
                        elapsed += time.perf_counter() - tick
                        base.save_checkpoint(cp, agent, env, ctx['signature'], elapsed)
                        reconcile_block(directory, agent)
                        base.write_json(root / 'progress.json', dict(stage='train', state='running', phase=phase,
                            task=task, joint_slots=env.t, total_joint_slots=cfg['training_slots'], block=agent.blocks, total_blocks=10,
                            completed_tasks=completed, total_tasks=total, task_training_seconds=elapsed,
                            sampled_rss_peak_mib=rss.peak / 2**20))
                        print(f'[v2] {task}: block {agent.blocks}/10, Q={diag["q_output_norm"]:.2f}, E={diag["model_output_norm"]:.2f}, '
                              f'accepted={diag["accepted_fraction"]:.3f}, train_seconds={elapsed:.1f}', flush=True)
                        budget(ctx, root, rss)
                    base.save_checkpoint(directory / 'final_model.pkl', agent, env, ctx['signature'], elapsed)
                    evaluation = base.read_json(directory / f'evaluation_{cfg["training_slots"]:05d}.json')
                    base.write_json(final, dict(signature=ctx['signature'], variant=variant, scenario=scenario, training_seed=seed,
                        training_joint_slots=env.t, training_seconds=elapsed, train_trace_hash=tr.trace_hash(),
                        fixed_reservoir_hash=fixed, final_parameter_hash=agent.parameter_hash(),
                        unique_real_transitions=agent.unique_real_seen, generated_presentations=agent.generated,
                        accepted_presentations=agent.accepted, **evaluation['summary']))
                    completed += 1
                    del env, tr, agent
                    gc.collect()
        summarize(ctx, root)
        budget(ctx, root, rss)
    if context()['signature'] != ctx['signature']:
        raise ValueError('source or v1 result drift at completion')
    all_done = sum((root / 'tasks' / task_name(v, sc, se) / 'final_metrics.json').exists()
                   for v in cfg['variants'] for sc, _ in ctx['cases'] for se in cfg['training_seeds'])
    result = dict(passed=True, signature=ctx['signature'], phase=phase, completed_tasks=completed, total_tasks=total,
                  matrix_completed_tasks=all_done, matrix_total_tasks=16,
                  sampled_process_rss_peak_mib=rss.peak / 2**20, disk_mib=base._tree_size(root) / 2**20,
                  direct_historical_append_certified=False)
    base.write_json(root / f'phase_completion_{phase}.json', result)
    if all_done == 16:
        base.write_json(root / 'completion.json', result)
    base.write_json(root / 'progress.json', dict(stage='complete', state='complete' if all_done == 16 else 'phase_complete', **result))
    return result
