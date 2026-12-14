"""Immutable common-data attribution with paired evaluation and stream resume."""
from __future__ import annotations

import gc
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from cvn_rl.experiments.dyna_esn_v1 import engine as base
from cvn_rl.experiments.dyna_esn_v2 import engine as previous
from cvn_rl.simulation.multi_env import MultiVehicleAccessEnv
from .agent import PairedDynaSystem, ROLES, array_hash

ROOT = base.ROOT
CONFIG = ROOT / 'configs/r2c3_dyna_esn_sample_controls_v3.json'
DESIGN = ROOT / 'revision_round2/review_comments/action_plans/r2c3_dyna_esn/design'
METRICS = ['per_vt_goodput_mbps', 'plr', 'contention_loss_rate', 'pu_access_violation_rate',
           'pu_active_violation_rate', 'request_channel_top1_fraction', 'real_td_abs_error_mean',
           'model_error_canonical_mean', 'q_output_norm', 'model_output_norm',
           'numerical_acceptance_fraction', 'semantic_match_fraction', 'numerical_mask_disagreement_fraction']
COMPARISONS = [('semantic', 'real_only'), ('random_equal', 'real_only'), ('semantic', 'random_equal')]


def context():
    cfg = base.read_json(CONFIG)
    old = previous.context()
    previous.verify(old, ROOT / old['config']['preflight_root'])
    if old['signature'] != cfg['v2_signature']:
        raise ValueError('v2 source drift')
    audit = base.read_json(ROOT / cfg['v2_audit'])
    if not audit['passed'] or audit['signature'] != old['signature'] or audit['matrix_completed_tasks'] != 16:
        raise ValueError('v2 completed audit missing or invalid')
    for key, digest in audit['input_hashes'].items():
        if base.sha(ROOT / key) != digest:
            raise ValueError(f'protected v2 output changed: {key}')
    if (cfg['training_seeds'] != [31, 37] or cfg['training_slots'] != 5000
            or cfg['evaluation_at'] != [0, 2500, 5000] or cfg['evaluation_trace_seeds'] != [958101, 958103]
            or cfg['branches'] != list(ROLES)
            or cfg['behavior'] != 'frozen_initial_q_epsilon_greedy_original_schedule'
            or cfg['q_budget'] != 'same_real_minibatches_and_adam_steps_add_equal_model_rows'):
        raise ValueError('unregistered v3 matrix/protocol')
    paths = [CONFIG, DESIGN / 'experiment_contract_v3_20261018.md', DESIGN / 'implementation_plan_v3_20261018.md',
             ROOT / 'scripts/dyna_esn_sample_controls_v3.py', ROOT / 'tests/test_dyna_esn_v3.py']
    paths += sorted(Path(__file__).parent.glob('*.py'))
    sources = {**old['sources'], **audit['input_hashes'],
               **{str(p.relative_to(ROOT)).replace('\\', '/'): base.sha(p) for p in paths}}
    signature = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    settings = {**old['base_settings'], **old['config']['variants']['readout_free']}
    return dict(config=cfg, settings=settings, cases=old['cases'], signature=signature,
                sources=sources, protected_v2_output_files=len(audit['input_hashes']))


def validate_output_roots(ctx, root, preflight_root):
    previous.validate_output_roots(ctx, root, preflight_root)
    cfg = base.read_json(previous.CONFIG)
    for target in (Path(root).resolve(), Path(preflight_root).resolve()):
        for key in ('result_root', 'preflight_root'):
            protected = (ROOT / cfg[key]).resolve()
            if target == protected or target in protected.parents or protected in target.parents:
                raise ValueError('output overlaps protected v2 result/preflight directory')


def system_for(ctx, env, seed):
    return PairedDynaSystem(env.trace.num_channels, env.trace.num_vehicles, seed, env.state_features,
                           ctx['settings'], env.action_mask_thresholds, ctx['config']['rng_stream_tags'])


def candidate_metrics(obj):
    # v2's accepted fields mean the numerical gate for this diagnostic pack.
    # Strip them: a frozen policy does not run v3's training-block selector.
    return {key: value for key, value in obj.items() if not key.startswith('accepted')}


def evaluate_branch(system, role, case, cfg, seeds=None, slots=None, warmup=None, split='v3_attribution_development_eval'):
    before = system.runtime_hash()
    agent = system.evaluation_agent(role)
    model_id = agent.parameter_hash()
    seeds = cfg['evaluation_trace_seeds'] if seeds is None else seeds
    slots = cfg['evaluation_warmup_slots'] + cfg['evaluation_scored_slots'] if slots is None else slots
    warmup = cfg['evaluation_warmup_slots'] if warmup is None else warmup
    traces = (base.trace(case, seed, slots, split) for seed in seeds)
    metrics, episodes = previous.evaluate(agent, case, traces, warmup, cfg['probe_stride'])
    if before != system.runtime_hash():
        raise AssertionError('evaluation mutated the live paired system')
    return dict(parameter_hash=model_id, metrics=candidate_metrics(metrics),
                episodes=[candidate_metrics(row) for row in episodes],
                model_diagnostic_scope='numerical candidate quality; actual retention is training-ledger only',
                system_runtime_unchanged=True)


def verify(ctx, root):
    report = base.read_json(root / 'preflight_passed.json')
    if not report['passed'] or report['signature'] != ctx['signature'] or report['sources'] != ctx['sources']:
        raise ValueError('missing/failed preflight or source/parent-result drift')
    return report


def inspect_matching(diag):
    rows = diag['epoch_matching']
    for row in rows:
        if row['semantic_selected_count'] != row['random_selected_count'] or row['quota'] != row['semantic_selected_count']:
            raise AssertionError('unmatched semantic/random quota')
        if sum(row['real_batch_sizes']) != row['real_count'] or sum(row['augmented_batch_sizes']) != row['quota']:
            raise AssertionError('sample presentations lost or duplicated')
        steps = len(row['real_batch_sizes'])
        if set(row['optimizer_updates'].values()) != {steps}:
            raise AssertionError('optimizer budgets differ')
    branches = diag['branches']
    if branches['real_only']['retained'] != 0 or branches['semantic']['retained'] != branches['random_equal']['retained']:
        raise AssertionError('retained model counts differ')
    if branches['semantic']['retained_wrong'] != 0:
        raise AssertionError('semantic selector retained incompatible masks')
    if len({b['optimizer_updates_in_block'] for b in branches.values()}) != 1:
        raise AssertionError('unmatched block update budget')


def budget(ctx, root, rss):
    previous.budget(ctx, root, rss)


def preflight(ctx, root):
    if (root / 'preflight_passed.json').exists():
        raise ValueError('preflight already frozen; use verify or a new isolated root')
    base.resource_check(ctx)
    start = time.perf_counter()
    base.write_json(root / 'progress.json', dict(stage='tests', state='running'))
    test_work = (root / 'pytest_work').resolve()
    if ROOT not in test_work.parents or root.resolve() not in test_work.parents or test_work.exists():
        raise ValueError('pytest work must be a fresh directory within this workspace preflight root')
    with (root / 'tests.log').open('w', encoding='utf-8') as output:
        try:
            completed = subprocess.run([sys.executable, '-m', 'pytest', 'tests/test_dyna_esn_v1.py', 'tests/test_dyna_esn_v2.py',
                                        'tests/test_dyna_esn_v3.py', '-q', '-o', 'faulthandler_timeout=20',
                                        '--basetemp', str(test_work), '-p', 'no:cacheprovider'],
                                       cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, timeout=120)
            code = completed.returncode
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError('test subprocess exceeded 120s; inspect tests.log for the blocked import/test') from exc
    if code:
        raise RuntimeError('behavior tests failed; see tests.log')
    cfg, pf = ctx['config'], ctx['config']['preflight']
    probes, ledger_bytes, max_checkpoint = [], 0, 0
    with base.RSSSampler(cfg['resources']['rss_sample_seconds']) as rss:
        for scenario, case in ctx['cases']:
            tr = base.trace(case, pf['seed'], pf['training_slots'], 'v3_preflight_train')
            env = MultiVehicleAccessEnv(tr, case)
            env.reset()
            system = system_for(ctx, env, pf['seed'])
            initial_q = {role: b.wq.copy() for role, b in system.branches.items()}
            initial_model, behavior, fixed = system.we.copy(), system.behavior_hash(), system.fixed_hash()
            base.write_json(root / 'progress.json', dict(stage='real_paired_block', state='running', scenario=scenario, branches=3, epochs=100))
            tick = time.perf_counter()
            previous.collect(env, system, pf['training_slots'])
            diag = system.train_block()
            training_seconds = time.perf_counter() - tick
            inspect_matching(diag)
            if system.unique_real_seen != 5000 or system.generated != 500000:
                raise AssertionError('common-data candidate/physical counters incorrect')
            if system.behavior_hash() != behavior or system.fixed_hash() != fixed or np.array_equal(initial_model, system.we):
                raise AssertionError('shared model/frozen collector invariant failed')
            for role, branch in system.branches.items():
                if np.array_equal(initial_q[role], branch.wq) or branch.optimizer.t != 2000 or branch.real_presentations != 500000:
                    raise AssertionError('readout did not train under the prescribed common budget')
            cp = root / f'{scenario}_system.pkl'
            base.save_checkpoint(cp, system, env, ctx['signature'], training_seconds)
            fresh = MultiVehicleAccessEnv(tr, case)
            fresh.reset()
            restored, elapsed = base.load_checkpoint(cp, fresh, ctx['signature'])
            if restored.runtime_hash() != system.runtime_hash() or fresh.t != env.t or elapsed != training_seconds:
                raise AssertionError('real system checkpoint round-trip mismatch')
            tick = time.perf_counter()
            evaluation = {role: evaluate_branch(system, role, case, cfg, seeds=[pf['seed'] + 101], slots=pf['evaluation_slots'],
                                               warmup=pf['evaluation_warmup_slots'], split='v3_preflight_eval') for role in ROLES}
            evaluation_seconds = time.perf_counter() - tick
            row = dict(scenario=scenario, passed=True, training_seconds=training_seconds, evaluation_seconds=evaluation_seconds,
                       trace_hash=tr.trace_hash(), diagnostics=diag, evaluation=evaluation,
                       checkpoint_bytes=cp.stat().st_size)
            probes.append(row)
            path = root / f'{scenario}_probe.json'
            base.write_json(path, row)
            ledger_bytes = max(ledger_bytes, len(json.dumps(diag).encode()))
            max_checkpoint = max(max_checkpoint, cp.stat().st_size)
            print(f'[v3 preflight] {scenario}: common 500 slots/100 epochs, three paired Q readouts, '
                  f'semantic=random quota {diag["branches"]["semantic"]["retained"]}, train={training_seconds:.2f}s', flush=True)
            del tr, env, fresh, system, restored
            gc.collect()
            budget(ctx, root, rss)
    if context()['signature'] != ctx['signature']:
        raise ValueError('source or protected parent output changed during preflight')
    disk_estimate = (max_checkpoint * 8 + ledger_bytes * 40 * 1.5) / 2**20 + 32
    if disk_estimate > cfg['resources']['maximum_run_disk_mib']:
        raise RuntimeError('projected disk exceeds bounded budget')
    result = dict(passed=True, signature=ctx['signature'], sources=ctx['sources'], tests_passed=True,
        v2_signature_unchanged=cfg['v2_signature'], protected_v2_output_files_unchanged=ctx['protected_v2_output_files'],
        real_common_streams=2, real_training_joint_slots=1000, real_training_vt_transitions=10000,
        q_learners_trained=6, epochs_per_stream=100, shared_model_instances=2,
        matching_quota_and_optimizer_budgets_passed=True, full_short_training_started=False,
        sampled_process_rss_peak_mib=rss.peak / 2**20, rss_sample_seconds=cfg['resources']['rss_sample_seconds'],
        gpu_used=False, vram_peak_mib=None, preflight_disk_mib=base._tree_size(root) / 2**20,
        projected_run_disk_mib_with_reserve=disk_estimate,
        projected_training_loop_seconds=sum(r['training_seconds'] for r in probes) * 20,
        projected_evaluation_seconds=sum(r['evaluation_seconds'] for r in probes) * 2 * 3 * 2000 / 128,
        estimates_are_not_guarantees=True, wall_seconds=time.perf_counter() - start, probes=probes,
        direct_historical_append_certified=False,
        interpretation='paired common-data attribution; model training shared; not v2 online-policy reproduction')
    base.write_json(root / 'preflight_passed.json', result)
    base.write_json(root / 'progress.json', dict(stage='preflight', state='complete', signature=ctx['signature']))
    return result


def stream_name(scenario, seed):
    return f'{scenario}__seed{seed}'


def ensure_evaluations(ctx, directory, system, case):
    if system.env_steps not in ctx['config']['evaluation_at']:
        return
    for role in ROLES:
        path = directory / f'evaluation_{role}_{system.env_steps:05d}.json'
        expected = system.evaluation_agent(role).parameter_hash()
        if path.exists():
            saved = base.read_json(path)
            if saved['signature'] != ctx['signature'] or saved['parameter_hash'] != expected:
                raise ValueError('evaluation identity mismatch')
            continue
        result = evaluate_branch(system, role, case, ctx['config'])
        base.write_json(path, dict(signature=ctx['signature'], branch=role, joint_slots=system.env_steps, **result))


def summarize(ctx, root):
    curves, epochs, coverage, deltas, endpoints = [], [], [], [], []
    for scenario, _ in ctx['cases']:
        for seed in ctx['config']['training_seeds']:
            directory = root / 'streams' / stream_name(scenario, seed)
            for path in sorted(directory.glob('evaluation_*.json')):
                row = base.read_json(path)
                curves.append(dict(scenario=scenario, training_seed=seed, branch=row['branch'], joint_slots=row['joint_slots'], **row['metrics']))
            blocks = [base.read_json(p) for p in sorted((directory / 'blocks').glob('*.json'))]
            for block in blocks:
                for epoch in block['epoch_matching']:
                    flat = {key: json.dumps(value, sort_keys=True) if isinstance(value, (list, dict)) else value for key, value in epoch.items()}
                    epochs.append(dict(scenario=scenario, training_seed=seed, block=block['block'], joint_slots=block['joint_slots'], **flat))
            if blocks:
                for role in ROLES:
                    real = blocks[-1]['branches'][role]['real_presentations']
                    generated = sum(b['shared_generated_in_block'] for b in blocks)
                    retained = sum(b['branches'][role]['retained'] for b in blocks)
                    feasible = sum(b['branches'][role]['retained_feasible'] for b in blocks)
                    wrong = sum(b['branches'][role]['retained_wrong'] for b in blocks)
                    coverage.append(dict(scenario=scenario, training_seed=seed, branch=role,
                        real_presentations=real, shared_candidates=generated, retained=retained,
                        retained_feasible=feasible, retained_semantic_wrong=wrong,
                        retention_fraction=retained / generated if generated else None,
                        retained_feasible_fraction=feasible / retained if retained else None,
                        retained_semantic_wrong_fraction=wrong / retained if retained else None,
                        q_optimizer_updates=blocks[-1]['branches'][role]['optimizer_updates_total']))
    lookup = {(r['branch'], r['scenario'], r['training_seed'], r['joint_slots']): r for r in curves}
    for child, parent in COMPARISONS:
        for scenario, _ in ctx['cases']:
            for seed in ctx['config']['training_seeds']:
                for point in ctx['config']['evaluation_at']:
                    c, p = lookup.get((child, scenario, seed, point)), lookup.get((parent, scenario, seed, point))
                    if c is None or p is None:
                        continue
                    row = dict(comparison=f'{child}-minus-{parent}', scenario=scenario, training_seed=seed, joint_slots=point)
                    for key in METRICS:
                        row[key + '_delta'] = c[key] - p[key] if c.get(key) is not None and p.get(key) is not None else None
                    deltas.append(row)
    for scenario, _ in ctx['cases']:
        for role in ROLES:
            group = [r for r in curves if r['scenario'] == scenario and r['branch'] == role and r['joint_slots'] == ctx['config']['training_slots']]
            if not group:
                continue
            row = dict(scenario=scenario, branch=role, training_seeds=len(group), uncertainty='sample SD over training seeds; diagnostic only')
            for key in METRICS:
                values = [r[key] for r in group if r[key] is not None]
                row[key + '_mean'] = float(np.mean(values)) if values else None
                row[key + '_sd'] = float(np.std(values, ddof=1)) if len(values) > 1 else None
            endpoints.append(row)
    for name, rows in [('learning_curve', curves), ('paired_deltas', deltas), ('epoch_matching', epochs),
                       ('training_coverage', coverage), ('endpoints', endpoints)]:
        base.write_csv(root / 'tables' / f'{name}.csv', rows)
    return curves


def run(ctx, root, preflight_root):
    verify(ctx, preflight_root)
    base.resource_check(ctx)
    identity = root / 'run_identity.json'
    if identity.exists() and base.read_json(identity)['signature'] != ctx['signature']:
        raise ValueError('existing v3 run belongs to a different source identity')
    base.write_json(identity, dict(signature=ctx['signature'], sources=ctx['sources'], config=ctx['config'], settings=ctx['settings']))
    cfg = ctx['config']
    total = len(ctx['cases']) * len(cfg['training_seeds'])
    completed = 0
    with base.RSSSampler(cfg['resources']['rss_sample_seconds']) as rss:
        for scenario, case in ctx['cases']:
            for seed in cfg['training_seeds']:
                if context()['signature'] != ctx['signature']:
                    raise ValueError('source/protected parent changed during v3 run')
                name = stream_name(scenario, seed)
                directory = root / 'streams' / name
                directory.mkdir(parents=True, exist_ok=True)
                final = directory / 'stream_complete.json'
                if final.exists():
                    if base.read_json(final)['signature'] != ctx['signature']:
                        raise ValueError('completed stream provenance mismatch')
                    completed += 1
                    continue
                tr = base.trace(case, seed, cfg['training_slots'], cfg['training_trace_split'])
                env = MultiVehicleAccessEnv(tr, case)
                env.reset()
                cp = directory / 'latest.pkl'
                if cp.exists():
                    system, elapsed = base.load_checkpoint(cp, env, ctx['signature'])
                else:
                    system, elapsed = system_for(ctx, env, seed), 0.
                previous.reconcile_block(directory, system)
                while True:
                    if system.env_steps in cfg['evaluation_at']:
                        base.write_json(root / 'progress.json', dict(stage='evaluation', state='running', stream=name,
                            joint_slots=env.t, completed_tasks=completed, total_tasks=total,
                            completed_policies=completed * 3, total_policies=total * 3))
                        ensure_evaluations(ctx, directory, system, case)
                        budget(ctx, root, rss)
                        summarize(ctx, root)
                    if env.t == tr.slots:
                        break
                    tick = time.perf_counter()
                    previous.collect(env, system, min(ctx['settings']['block_slots'], tr.slots - env.t))
                    diag = system.train_block()
                    elapsed += time.perf_counter() - tick
                    inspect_matching(diag)
                    if system.env_steps != env.t:
                        raise AssertionError('collector/environment timing mismatch')
                    base.save_checkpoint(cp, system, env, ctx['signature'], elapsed)
                    previous.reconcile_block(directory, system)
                    base.write_json(root / 'progress.json', dict(stage='train', state='running', stream=name,
                        joint_slots=env.t, total_joint_slots=cfg['training_slots'], block=system.blocks, total_blocks=10,
                        completed_tasks=completed, total_tasks=total, completed_policies=completed * 3, total_policies=total * 3,
                        stream_training_seconds=elapsed, sampled_rss_peak_mib=rss.peak / 2**20))
                    print(f'[v3] {name}: block {system.blocks}/10, common slots={env.t}, '
                          f'semantic=random samples={diag["branches"]["semantic"]["retained"]}, '
                          f'Q steps/branch={diag["branches"]["real_only"]["optimizer_updates_in_block"]}, seconds={elapsed:.1f}', flush=True)
                    budget(ctx, root, rss)
                base.save_checkpoint(directory / 'final_system.pkl', system, env, ctx['signature'], elapsed)
                for role in ROLES:
                    evaluation = base.read_json(directory / f'evaluation_{role}_{system.env_steps:05d}.json')
                    base.write_json(directory / f'final_{role}.json', dict(signature=ctx['signature'], branch=role,
                        scenario=scenario, training_seed=seed, **evaluation['metrics'],
                        q_optimizer_updates=system.branches[role].optimizer.t,
                        model_presentations=system.branches[role].model_presentations))
                base.write_json(final, dict(signature=ctx['signature'], scenario=scenario, training_seed=seed,
                    common_training_joint_slots=env.t, unique_real_vt_transitions=system.unique_real_seen,
                    shared_model_candidates=system.generated, common_training_seconds=elapsed,
                    train_trace_hash=tr.trace_hash(), fixed_reservoir_hash=system.fixed_hash(),
                    frozen_behavior_hash=system.behavior_hash(), system_parameter_hash=system.parameter_hash(),
                    completed_policies=3))
                completed += 1
                del env, tr, system
                gc.collect()
        summarize(ctx, root)
        budget(ctx, root, rss)
    if context()['signature'] != ctx['signature'] or completed != total:
        raise ValueError('completion/source mismatch')
    result = dict(passed=True, signature=ctx['signature'], completed_tasks=completed, total_tasks=total,
                  completed_policies=completed * 3, total_policies=total * 3,
                  sampled_process_rss_peak_mib=rss.peak / 2**20, disk_mib=base._tree_size(root) / 2**20,
                  shared_data_and_quota_matching=True, direct_historical_append_certified=False)
    base.write_json(root / 'completion.json', result)
    base.write_json(root / 'progress.json', dict(stage='complete', state='complete', **result))
    return result
