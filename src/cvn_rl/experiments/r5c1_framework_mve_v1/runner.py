"""Frozen-budget MVE orchestration around the unmodified, accepted v1 engine."""
import argparse
import copy
import gc
import json
import os
from pathlib import Path
import platform
import time
import traceback
import uuid
import numpy as np
import torch
from ..r5c1_framework_v1.protocol import ROOT, read, write as raw_write, sha, runtime, tree_hash
from ..r5c1_framework_v1.sources import verify_manifest
from ..r5c1_framework_v1.runner import build, writer, paths
from ..r5c1_framework_v1.checkpoint import save, load
from ..r5c1_framework_v1.evaluation import evaluate
from ..r5c1_framework_v1.metrics import Counters
from ..r5c1_framework_v1.preflight import learner_report, weight_identity
from ..r5c1_framework_v1.cost import check_resources

SPEC = ROOT / 'revision_round2/review_comments/action_plans/r5c1_framework_comparison/design/mve_design_v1_20261021.json'
ROWS = ['A1', 'A2', 'B1', 'B2']
VERIFY_ROOT = ROOT / 'tmp/r5c1_mve_verification_20261021'


def write(path, data):
    # Windows readers may transiently hold the destination. Retry only publication.
    for attempt in range(12):
        try:
            return raw_write(path, data)
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(.05 * (attempt + 1))


def specification():
    spec = read(SPEC)
    if (spec['schema'] != 'r5c1_framework_mve_design_v1' or
        spec['training']['controlled_slots_per_row'] != 20000 or
        spec['validation']['checkpoints'] != [0, 5000, 10000, 20000] or
        spec['accounting']['total_logical_physical_slots'] != 143200):
        raise ValueError('unexpected MVE scientific definition')
    verify_manifest(spec['immutable_sources_and_assets'])
    return spec


def source_identity(spec):
    sources = dict(spec['immutable_sources_and_assets'])
    files = list(Path(__file__).parent.glob('*.py'))
    files += [ROOT / 'scripts/r5c1_framework_mve_v1.py', SPEC]
    sources.update({p.relative_to(ROOT).as_posix(): sha(p) for p in files})
    return sources


def continuation_hash(engine):
    state = engine.__getstate__()
    state.pop('mve', None)
    state.pop('preflight_tracking', None)
    state['costs'] = {}
    if state['env'] is not None:
        state['env'].last_control_seconds = 0.
    return tree_hash(state)


def verification():
    spec = specification(); sources = source_identity(spec)
    folder = VERIFY_ROOT / time.strftime('%Y%m%d_%H%M%S')
    folder.mkdir(parents=True, exist_ok=False)
    receipts = []
    for row in ROWS:
        # These copies are for recovery checks only; the MVE creates fresh learners.
        engine, _ = load(ROOT / 'tmp/r5c1_framework_comparison_v1_preflight/tasks' / row / '65105001/active')
        save(folder / row, engine, 1, sources)
        restored, _ = load(folder / row)
        a = [engine.step() for _ in range(16)]
        b = [restored.step() for _ in range(16)]
        if tree_hash(a) != tree_hash(b) or continuation_hash(engine) != continuation_hash(restored):
            raise AssertionError(f'{row}: pending/RNG/replay continuation differs')
        before = engine.training_hash()
        result = evaluate(engine, spec['seeds']['validation'][0], 16)
        if result['score']['slots'] != 16 or engine.training_hash() != before:
            raise AssertionError(f'{row}: evaluation isolation failed')
        receipts.append({'row': row, 'next_16_slots_exact': True, 'evaluation_parent_unchanged': True,
                         'extra_evaluation_physical': 516, 'extra_recovery_physical': 32})
        if row == 'B1':
            engine.har_target = 100; engine.har_remaining = 1000; engine.har_vehicle = 0
            engine.drain_har(32)
            save(folder / 'HAR', engine, 1, sources)
            restored, _ = load(folder / 'HAR')
            engine.drain_har(32); restored.drain_har(32)
            if continuation_hash(engine) != continuation_hash(restored):
                raise AssertionError('HAR mid-block restore differs')
            receipts[-1]['HAR_next_32_updates_exact'] = True
        del engine, restored
        gc.collect()
    result = {'schema': 'r5c1_mve_verification_v1', 'passed': True, 'sources': sources,
              'spec_sha256': sha(SPEC), 'receipts': receipts, 'MVE_training_started': False,
              'used_P6_weights_for_verification_only': True,
              'extra_physical_slots_outside_MVE': 4 * (516 + 32),
              'extra_HAR_individual_updates_outside_MVE': 96,
              'result_root': folder.relative_to(ROOT).as_posix()}
    write(VERIFY_ROOT / 'verification.json', result)
    return result


def metadata(engine):
    result = {'controlled': engine.controlled, 'local_t': engine.t, 'HAR_remaining': engine.har_remaining,
              'learners': learner_report(engine), 'weights': weight_identity(engine)}
    for a in engine.agents.members:
        modules = [a.model] if engine.row == 'A1' else [a.har, a.actor, a.critic, a.target_actor, a.target_critic] if engine.row == 'B1' else [a.core.q_net, a.core.target_net]
        if any(not bool(torch.isfinite(p).all()) for module in modules for p in module.parameters()):
            raise ValueError('nonfinite model weights')
    return result


def start_episode(engine, spec, index):
    engine.start(spec['seeds']['train'][index], 5200, 200, None, 'mve_train')
    engine.mve['episode_controlled_start'] = engine.controlled
    engine.mve['window'] = None
    engine.mve['window_reward'] = 0.


def training_step(engine):
    active = engine.t >= engine.passive
    m = engine.mve
    if active and m['window'] is None:
        m['window'] = Counters(engine.env.inventory())
    begin = time.perf_counter()
    event = engine.step()
    m['slot_wall_seconds'] += time.perf_counter() - begin
    m['physical_slots'] += 1
    m['passive_slots'] += int(not active)
    # Post-execution auditing only: true gains never enter a policy observation.
    channels = event['channels']; power = event['executed_mw']
    use = channels >= 0
    expected_interference = np.bincount(channels[use], weights=power[use] * engine.env.bundle.arrays['gain_pu_true'][engine.t-1, np.flatnonzero(use), channels[use]], minlength=10)
    if not np.allclose(expected_interference, event['interference_mw'], atol=1e-12, rtol=1e-10):
        raise AssertionError('actual executed power/interference mismatch')
    if np.any((power == 0) & (event['served_bits'] != 0)):
        raise AssertionError('service without executed power')
    if engine.panel == 'B' and use.any():
        cap = engine.env.bundle.arrays['cap_mw'][engine.t-1, np.flatnonzero(use), channels[use]]
        if np.any(power[use] > cap + 1e-12) or np.any(power[use] > event['proposal_mw'][use] + 1e-12):
            raise AssertionError('UL actual power exceeds proposal/cap')
        if len(set(channels[power > 0])) != int(np.sum(power > 0)):
            raise AssertionError('UL sequential channel allocation conflicted')
    if active:
        m['window'].add(event)
        m['window_reward'] += float(np.sum(event['reward']))
        if engine.controlled % 500 == 0:
            value = m['window'].export()
            value.update(controlled=engine.controlled, reward_per_VT_slot=m['window_reward'] / (10 * value['slots']))
            value['learners'] = copy.deepcopy(learner_report(engine))
            m['training_windows'].append(value)
            m['window'] = None; m['window_reward'] = 0.
    return event


def commit(engine, folder, sources, root, reason):
    active = folder / 'active'
    seq = read(active / 'commit.json')['sequence'] + 1 if (active / 'commit.json').exists() else 1
    observations = []
    begin = time.perf_counter()
    meta = save(active, engine, seq, sources, observer=lambda phase: observations.append({'phase': phase, **check_resources(root)}))
    result = {'sequence': seq, 'reason': reason, 'seconds': time.perf_counter() - begin,
              'controlled': engine.controlled, 'HAR_remaining': engine.har_remaining,
              'bytes': (active / meta['payload']).stat().st_size, 'resources': observations,
              'payload_sha256': meta['payload_sha256']}
    write(folder / 'checkpoint_receipts' / f'{seq:08d}.json', result)
    return result


def ensure_evaluation(engine, folder, kind, seeds, score, sources):
    identity = engine.policy_hash()
    for seed in seeds:
        target = folder / kind / f's{engine.controlled}' / f'{seed}.json'
        if target.exists():
            existing = read(target)
            if existing['parent_hash'] != identity or existing['MVE_spec_sha256'] != sha(SPEC):
                raise ValueError('evaluation identity conflict')
            continue
        begin = time.perf_counter()
        result = evaluate(engine, seed, score)
        result.update(parent_hash=identity, kind=kind, MVE_spec_sha256=sha(SPEC),
                      research_evidence=False, training_repeats=1,
                      wall_seconds=time.perf_counter() - begin)
        write(target, result)


def snapshot(engine, folder):
    value = metadata(engine)
    value.update(costs=copy.deepcopy(engine.costs), signal_requirements=dict(engine.signal_requirements),
                 training_physical_slots=engine.mve['physical_slots'], training_passive_slots=engine.mve['passive_slots'],
                 slot_wall_seconds=engine.mve['slot_wall_seconds'], training_windows=engine.mve['training_windows'],
                 episodes=engine.mve['episodes'], initial_weights=engine.mve['initial_weights'])
    write(folder / 'training_snapshot.json', value)


def publish(root, engine, phase, completed, started):
    spec = read(SPEC)
    planning = {'A1': 600., 'A2': 180., 'B1': 1500., 'B2': 170.}
    remaining = sum(v for k, v in planning.items() if k not in completed and k != engine.row)
    remaining += planning[engine.row] * max(0, 1 - engine.controlled / 20000)
    value = {'schema': 'r5c1_mve_progress_v1', 'stage': 'MVE_development', 'research_evidence': False,
             'phase': phase, 'time_local': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
             'pid': os.getpid(), 'row': engine.row, 'controlled': engine.controlled,
             'local_t': engine.t, 'HAR_remaining': engine.har_remaining, 'completed_rows': completed,
             'elapsed_seconds_this_process': time.perf_counter() - started,
             'estimated_remaining_seconds_planning_only': remaining,
             'resources': check_resources(root), 'spec_sha256': sha(SPEC)}
    write(root / 'progress.json', value)
    print(json.dumps({k: value[k] for k in ['phase', 'row', 'controlled', 'HAR_remaining', 'completed_rows']}, ensure_ascii=False), flush=True)
    if value['elapsed_seconds_this_process'] >= spec['resource_planning']['review_trigger_elapsed_minutes'] * 60:
        raise TimeoutError('MVE 60-minute review trigger; save and mark incomplete')


def run():
    spec = specification(); sources = source_identity(spec)
    proof = read(VERIFY_ROOT / 'verification.json')
    if not proof['passed'] or proof['sources'] != sources:
        raise ValueError('current MVE verification required')
    root = ROOT / spec['output_root_planned']
    with writer(root):
        manifest_path = root / 'run_manifest.json'
        if manifest_path.exists():
            manifest = read(manifest_path)
            if manifest['sources'] != sources:
                raise ValueError('resume source/spec drift')
        else:
            manifest = {'schema': 'r5c1_mve_run_v1', 'stage': 'MVE_development', 'research_evidence': False,
                        'formal_release': False, 'sources': sources, 'spec_sha256': sha(SPEC),
                        'created_local': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'MVE_training_started': True,
                        'python': platform.python_version(), 'torch': torch.__version__,
                        'device': 'cpu', 'threads': 4, 'seed_registry': spec['seeds'],
                        'verification_sha256': sha(VERIFY_ROOT / 'verification.json'), 'sessions': []}
        session = {'id': uuid.uuid4().hex, 'pid': os.getpid(), 'started_local': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
        manifest['sessions'].append(session); write(manifest_path, manifest)
        started = time.perf_counter(); completed = []
        engine = None; folder = None
        from .reporting import render
        try:
            for row in ROWS:
                folder = root / 'tasks' / row
                if (folder / 'complete.json').exists():
                    receipt = read(folder / 'complete.json'); verify_manifest(receipt['outputs'])
                    if receipt['sources'] != sources:
                        raise ValueError('completed MVE source drift')
                    completed.append(row); continue
                active = folder / 'active'
                if (active / 'commit.json').exists():
                    engine, meta = load(active)
                    if engine.row != row or engine.agents.root != spec['seeds']['policy_root'] or engine.mve['spec_sha256'] != sha(SPEC):
                        raise ValueError('MVE active task identity')
                    write(folder / 'recovery' / f'{session["id"]}.json', {
                        'committed_controlled': engine.controlled, 'HAR_remaining': engine.har_remaining,
                        'note': 'resume from committed state; any previous uncommitted work is not new data'})
                else:
                    engine = build(row, spec['seeds']['policy_root'], paths(), True)
                    engine.mve = {'spec_sha256': sha(SPEC), 'initial_weights': weight_identity(engine),
                                  'episodes': [], 'training_windows': [], 'physical_slots': 0,
                                  'passive_slots': 0, 'slot_wall_seconds': 0.}
                    start_episode(engine, spec, 0)
                    commit(engine, folder, sources, root, 'initial')
                publish(root, engine, 'validation_or_training', completed, started)
                if engine.controlled == 0:
                    ensure_evaluation(engine, folder, 'validation', spec['seeds']['validation'], 1000, sources)
                    check_resources(root); render(root, spec)
                while True:
                    if engine.har_remaining:
                        engine.drain_har(1000)
                        commit(engine, folder, sources, root, 'HAR_1000_individual')
                        snapshot(engine, folder)
                        publish(root, engine, 'HAR', completed, started)
                        continue
                    if engine.t == engine.slots:
                        if engine.controlled in spec['validation']['checkpoints']:
                            publish(root, engine, 'validation', completed, started)
                            ensure_evaluation(engine, folder, 'validation', spec['seeds']['validation'], 1000, sources)
                            check_resources(root); render(root, spec)
                        if engine.controlled == 20000:
                            break
                        start_episode(engine, spec, engine.controlled // 5000)
                    training_step(engine)
                    if engine.t == engine.slots:
                        engine.mve['episodes'].append({'seed': engine.physical_seed, 'physical_hash': engine.physical_hash,
                                                       'controlled': engine.controlled, 'counts': engine.total.export()})
                        commit(engine, folder, sources, root, 'episode_5000_controlled')
                        snapshot(engine, folder); render(root, spec)
                    if engine.controlled and engine.controlled % 1000 == 0 and engine.t > engine.passive:
                        publish(root, engine, 'training', completed, started)
                publish(root, engine, 'development_endpoint', completed, started)
                ensure_evaluation(engine, folder, 'development_endpoint', spec['seeds']['development_endpoint'], 2500, sources)
                snapshot(engine, folder)
                report = metadata(engine)
                if any(report['weights'][v][name] == old for v, entry in enumerate(engine.mve['initial_weights']) for name, old in entry.items()):
                    raise AssertionError('required network did not change')
                if row == 'B1' and not all(x['HAR_updates'] == 1300 and x['DDPG_updates'] > 14000 for x in report['learners']):
                    raise AssertionError('incomplete B1 learning phases')
                if engine.controlled != 20000 or engine.mve['physical_slots'] != 20800 or engine.mve['passive_slots'] != 800:
                    raise AssertionError('training clock mismatch')
                check_resources(root)
                outputs = {p.relative_to(ROOT).as_posix(): sha(p) for p in folder.rglob('*.json') if p.name != 'complete.json'}
                write(folder / 'complete.json', {'row': row, 'controlled': engine.controlled, 'sources': sources,
                                                 'outputs': outputs, 'research_evidence': False, 'passed': True})
                completed.append(row); render(root, spec)
                publish(root, engine, 'row_complete', completed, started)
                del engine; engine = None; gc.collect()
            from .reporting import acceptance
            result = acceptance(root, spec)
            session.update(completed=True, wall_seconds=time.perf_counter() - started)
            manifest['complete'] = True; manifest['acceptance'] = result
            write(manifest_path, manifest)
            write(root / 'completion.json', result)
            write(root / 'progress.json', {'phase': 'complete', 'completed_rows': completed,
                                          'total_logical_physical_slots': 143200, 'research_evidence': False,
                                          'resources': check_resources(root), 'wall_seconds_this_process': session['wall_seconds']})
            return result
        except BaseException as error:
            details = {'type': type(error).__name__, 'message': str(error), 'traceback': traceback.format_exc(),
                       'row': engine.row if engine is not None else None,
                       'attempted_controlled': engine.controlled if engine is not None else None,
                       'attempted_physical_slots': engine.mve['physical_slots'] if engine is not None else None}
            # Time/resource review triggers deliberately keep a concrete resumable point.
            if isinstance(error, TimeoutError) and engine is not None:
                commit(engine, folder, sources, root, 'time_review_trigger')
            if folder is not None and (folder / 'active/commit.json').exists():
                details['committed_checkpoint'] = read(folder / 'active/commit.json')
            write(root / 'interruptions' / f'{session["id"]}.json', details)
            session.update(completed=False, wall_seconds=time.perf_counter() - started, error=details['message'])
            write(manifest_path, manifest)
            write(root / 'progress.json', {'phase': 'incomplete', **details})
            raise


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['verify', 'run', 'report', 'status'])
    args = parser.parse_args()
    runtime()
    if args.action == 'verify':
        result = verification()
        print(json.dumps({k: v for k, v in result.items() if k != 'sources'}, indent=2))
    elif args.action == 'run':
        print(json.dumps(run(), indent=2))
    elif args.action == 'report':
        from .reporting import render
        spec = specification(); render(ROOT / spec['output_root_planned'], spec)
    else:
        spec = read(SPEC); path = ROOT / spec['output_root_planned'] / 'progress.json'
        print(json.dumps(read(path) if path.exists() else {'phase': 'not_started'}, indent=2))
