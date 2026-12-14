"""Reuse frozen evaluator and physics; append Reference120 in an isolated result root."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from copy import deepcopy
import multiprocessing as mp
from pathlib import Path
import time
import pandas as pd

from cvn_rl.experiments.vt_pu_current_figures_v1 import engine as parent
from cvn_rl.simulation.revision_physics_spec import read_json, file_hash, digest
from .core import POINTS, compare_replay

ROOT = parent.ROOT
CONTRACT = parent.DOC / 'design/reference120_extension_contract_20261016.md'


def context():
    previous = parent.context('full25')
    frozen = parent.read(previous, previous['root'] / 'protocol_frozen.json')
    analysis = parent.read(previous, previous['root'] / 'analysis_manifest.json')
    verified = parent.read(previous, previous['root'] / 'verification.json')
    if not verified['passed'] or verified['episodes'] != 1125:
        raise ValueError('Complete parent evaluation required')
    protected = {**previous['protected'], **previous['sources'], **frozen['prepared_files'], **analysis['outputs']}
    for name in ['protocol_frozen.json', 'analysis_manifest.json', 'verification.json', 'pilot.json']:
        p = previous['root'] / name
        protected[str(p)] = file_hash(p)
    for p in sorted((previous['root'] / 'episodes').glob('*.json')):
        protected[str(p)] = file_hash(p)
    sources = {str(p): file_hash(p) for p in [CONTRACT, ROOT / 'scripts/vt_pu_reference120_extension_v1.py',
        ROOT / 'tests/test_vt_pu_reference120_extension_v1.py', *sorted(Path(__file__).parent.glob('*.py'))]}
    config = deepcopy(previous['config'])
    config.update(version='vt_pu_reference120_extension_v1', points=deepcopy(POINTS),
        output_root='results/revision_round2/r2_r02c01_r05c03_vt_pu_reference120_extension_v1')
    source = next(c for c in previous['base']['config']['conditions'] if c['condition_id'] == 'high120_reference')
    if source['speed_kmh'] != 120 or source['changes'] != {}:
        raise ValueError('Reference120 source is not the unperturbed 120-km/h world')
    ctx = {**previous, 'figure_parent': previous, 'config': config, 'sources': sources, 'protected': protected,
        'root': ROOT / config['output_root'] / 'full25'}
    ctx['signature'] = digest(dict(config=config, sources=sources, protected=protected,
        parent_signature=previous['signature'], purpose='Reference120 completion only; no training'))
    parent.check(ctx)
    return ctx


def prepare(ctx):
    marker = ctx['root'] / 'protocol_frozen.json'
    if marker.exists():
        result = parent.read(ctx, marker)
        parent.original.verify_files(result['prepared_files'])
        return result
    validation = parent.read(ctx, ctx['root'] / 'validation.json')
    if not validation['passed']:
        raise ValueError('Validation required before freeze')
    previous = ctx['figure_parent']
    identities = parent.read(previous, previous['root'] / 'retained_policies.json')
    parent.write(ctx, ctx['root'] / 'retained_policies.json', dict(policies=identities['policies'],
        source_parent_signature=previous['signature'], calibration_parameter_hash=ctx['parameters']['parameter_hash']))
    pd.DataFrame(parent.tasks(ctx)).to_csv(ctx['root'] / 'tasks.csv', index=False)
    prepared = {str(ctx['root'] / n): file_hash(ctx['root'] / n)
                for n in ['validation.json', 'retained_policies.json', 'tasks.csv']}
    if len(parent.tasks(ctx)) != 225:
        raise ValueError('Expected 225 new Reference120 episodes')
    parent.check(ctx)
    return parent.write(ctx, marker, dict(episodes=225, new_training_tasks=0, policies=3, evaluation_traces=25,
        points=POINTS, config=ctx['config'], sources=ctx['sources'], protected_files=ctx['protected'],
        prepared_files=prepared, parent_signature=previous['signature'], parent_verification_episodes=1125,
        statistical_scope='Same reused common trace pool and training-seed bootstrap as parent; not independent confirmation',
        reference_definition='No injected position noise, extra CAM delay or gain bias; shadow SD4 dB, Rician K3 dB; speed120',
        deployment_rules='Identical retained T_service_3200b policies, P2, OL review, C coordination and calibrated cap times factor1/2/4'))


def pilot_worker(args):
    ctx, seed = args
    agent = parent.upstream.load_reference(ctx['parent'], seed, False)
    previous = ctx['figure_parent']
    point = next(p for p in previous['config']['points'] if p['point_id'] == 'joint_120_x1')
    b, trace, margins = parent.case(ctx, point, 860101)
    result = parent.service.evaluate_episode(ctx, agent, b, trace, margins, 'service_3200b')
    path = previous['root'] / 'episodes' / f'joint_120_x1_e860101_p{seed}.json'
    old = parent.read(previous, path)
    matched = compare_replay(old, result)
    if matched < 80:
        raise AssertionError('Insufficient parent numeric fields replayed')
    parent.write(ctx, ctx['root'] / 'pilot' / f'replay_p{seed}.json',
        dict(passed=True, policy_seed=seed, matched_numeric_fields=matched,
             parent_episode_file_hash=file_hash(path), **result))
    task = next(t for t in parent.tasks(ctx) if t['point_id'] == 'reference_120_x1'
                and t['evaluation_seed'] == 860101 and t['policy_seed'] == seed)
    destination = ctx['root'] / 'episodes' / f'{task["task_id"]}.json'
    if not destination.exists():
        b, trace, margins = parent.case(ctx, POINTS[0], 860101)
        result = parent.service.evaluate_episode(ctx, agent, b, trace, margins, 'service_3200b')
        parent.write(ctx, destination, {**result, 'task': task, 'source_condition': 'high120_reference',
            'effective_margin_min': float(margins.min()), 'effective_margin_max': float(margins.max()),
            'independent_confirmation': False})
    else:
        parent.read(ctx, destination)
    return dict(policy_seed=seed, matched_numeric_fields=matched)


def pilot(ctx):
    prepare(ctx)
    marker = ctx['root'] / 'pilot.json'
    if marker.exists():
        return parent.read(ctx, marker)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=3, mp_context=mp.get_context('spawn')) as executor:
        pending = {executor.submit(pilot_worker, (ctx, s)) for s in ctx['config']['policy_seeds']}
        results = []
        while pending:
            done, pending = wait(pending, timeout=15, return_when=FIRST_COMPLETED)
            for future in done:
                results.append(future.result())
            parent.progress(ctx, 'pilot', len(list((ctx['root'] / 'episodes').glob('*.json'))))
    parent.check(ctx)
    return parent.write(ctx, marker, dict(passed=True, parent_replays=3, new_reference120_pilot_episodes=3,
        pilot_episodes_included_in_225=True, worker_results=results, wall_seconds=time.perf_counter()-started))


def evaluate(ctx):
    prepare(ctx)
    if not parent.read(ctx, ctx['root'] / 'pilot.json')['passed']:
        raise ValueError('Pilot required')
    started = time.perf_counter()
    parent.run_pool(ctx)
    parent.check(ctx)
    parent.report(ctx)
    result = parent.verify(ctx)
    parent.progress(ctx, 'evaluated', 225, elapsed_seconds=time.perf_counter()-started)
    return result
