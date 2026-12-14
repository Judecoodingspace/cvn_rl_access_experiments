"""Manual 20k preview only, with complete checkpoints and deterministic resume."""
import copy
import gc
import os
import signal
import time
import traceback
from contextlib import contextmanager
import numpy as np
from ..r5c1_framework_v1.protocol import read, sha, runtime, tree_hash
from ..r5c1_framework_v1.runner import writer
from ..r5c1_framework_v1.checkpoint import save, load
from ..r5c1_framework_v1.metrics import Counters
from ..r5c1_framework_v1.preflight import learner_report
from ..r5c1_framework_v1.cost import check_resources
from ..r5c1_framework_v1.sources import verify_manifest
from .protocol import SPEC, RUN_ROOT, PROOF, ROWS, specification, sources, write
from .engine import build, evaluate, frozen_weights, audit_event


@contextmanager
def defer_interrupts():
    state = {'requested': False}
    def request(signum, frame):
        state['requested'] = True
        print('Stop requested; finishing the current atomic work unit before checkpointing.', flush=True)
    previous = signal.signal(signal.SIGINT, request)
    try: yield state
    finally: signal.signal(signal.SIGINT, previous)


def initialize_tracking(engine):
    engine.preview = {'physical_slots': 0, 'passive_slots': 0, 'training_windows': [],
                      'episodes': [], 'window': None, 'window_reward': 0.,
                      'slot_wall_seconds': 0., 'initial_weights': frozen_weights(engine)}


def training_step(engine):
    p = engine.preview; active = engine.t >= engine.passive
    if active and p['window'] is None: p['window'] = Counters(engine.env.inventory())
    begin = time.perf_counter(); event = engine.step(); p['slot_wall_seconds'] += time.perf_counter()-begin
    audit_event(engine, event)
    p['physical_slots'] += 1; p['passive_slots'] += int(not active)
    if active:
        p['window'].add(event); p['window_reward'] += float(np.sum(event['reward']))
        if engine.controlled % 500 == 0:
            item = p['window'].export()
            item.update(controlled=engine.controlled, reward_per_VT_slot=p['window_reward']/(10*item['slots']))
            p['training_windows'].append(item); p['window'] = None; p['window_reward'] = 0.
    return event


def snapshot(engine, folder):
    p = engine.preview
    value = {'row': engine.row, 'controlled': engine.controlled, 'local_t': engine.t,
             'HAR_remaining': engine.har_remaining, 'learners': learner_report(engine),
             'weights': frozen_weights(engine), 'initial_weights': p['initial_weights'],
             'costs': engine.costs, 'signal_requirements': engine.signal_requirements,
             'training_physical_slots': p['physical_slots'], 'training_passive_slots': p['passive_slots'],
             'slot_wall_seconds': p['slot_wall_seconds'], 'training_windows': p['training_windows'],
             'episodes': p['episodes']}
    write(folder / 'training_snapshot.json', value)


def commit(engine, folder, binding, root, reason):
    active = folder / 'active'
    seq = read(active / 'commit.json')['sequence']+1 if (active / 'commit.json').exists() else 1
    observed = []
    begin = time.perf_counter()
    result = save(active, engine, seq, binding, observer=lambda phase: observed.append({'phase': phase, **check_resources(root)}))
    write(folder / 'checkpoint_receipts' / f'{seq:08d}.json', {
        'controlled': engine.controlled, 'HAR_remaining': engine.har_remaining, 'reason': reason,
        'seconds': time.perf_counter()-begin, 'bytes': (active / result['payload']).stat().st_size,
        'resources': observed, 'payload_sha256': result['payload_sha256']})
    return result


def ensure_validation(engine, folder, spec):
    target = folder / 'validation' / f's{engine.controlled}' / f'{spec["evaluation"]["validation_seeds"][0]}.json'
    identity = engine.policy_hash()
    if target.exists():
        existing = read(target)
        if existing['parent_hash'] != identity or existing['spec_sha256'] != sha(SPEC):
            raise ValueError('existing validation belongs to different weights/spec')
        return
    begin = time.perf_counter()
    result = evaluate(engine, spec['evaluation']['validation_seeds'][0], spec['evaluation']['validation_score'])
    result.update(parent_hash=identity, spec_sha256=sha(SPEC), kind='validation', research_evidence=False,
                  training_repeats=1, wall_seconds=time.perf_counter()-begin)
    write(target, result)


def publish(root, engine, phase, completed, elapsed):
    counts = {row: (read(root / 'tasks' / row / 'training_snapshot.json')['controlled']
                    if (root / 'tasks' / row / 'training_snapshot.json').exists() else 0) for row in ROWS}
    if engine is not None: counts[engine.row] = engine.controlled
    value = {'schema': 'r5c1_v3_preview_progress', 'phase': phase, 'pid': os.getpid(),
             'time_local': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'row': engine.row if engine else None,
             'controlled': engine.controlled if engine else None, 'HAR_remaining': engine.har_remaining if engine else 0,
             'row_controlled': counts, 'target_per_row': 20000, 'completed_rows': completed,
             'elapsed_seconds_this_session': elapsed, 'resources': check_resources(root),
             'training_repeats': 1, 'automatic_continuation_beyond_20k': False}
    write(root / 'progress.json', value)
    print(f"{value['time_local']} {phase}: {value['row']} {value['controlled']}/20000 HAR={value['HAR_remaining']} completed={','.join(completed)}", flush=True)


def run():
    runtime(); spec = specification(); binding = sources()
    proof = read(PROOF)
    if not proof.get('passed') or proof.get('sources') != binding:
        raise ValueError('matching v3 Preflight is required; run preflight first')
    from .reporting import render
    root = RUN_ROOT; started = time.perf_counter(); engine = None; folder = None; completed = []
    safe_point = True
    with writer(root), defer_interrupts() as interruption:
        manifest_path = root / 'run_manifest.json'
        if manifest_path.exists():
            if read(manifest_path)['sources'] != binding: raise ValueError('resume source/spec drift')
        else:
            write(manifest_path, {'schema': 'r5c1_v3_manual_preview', 'sources': binding, 'spec_sha256': sha(SPEC),
                  'preflight_sha256': sha(PROOF), 'created_local': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                  'training_started_by_manual_command': True, 'endpoint': 20000, 'training_repeats': 1,
                  'old_RL_or_Preflight_weights_used': False, 'formal_release': False,
                  'expected_logical_physical_slots': 143200})
        if (root / 'preview_20k_complete.json').exists():
            verify_manifest(read(root / 'preview_20k_complete.json')['sources'])
            for row in ROWS: verify_manifest(read(root / 'tasks' / row / 'preview_complete.json')['outputs'])
            print('All four 20k rows are complete; no training repeated and no automatic continuation.', flush=True)
            return
        try:
            for row in ROWS:
                folder = root / 'tasks' / row
                if (folder / 'preview_complete.json').exists():
                    receipt = read(folder / 'preview_complete.json')
                    if receipt['sources'] != binding: raise ValueError('completed preview source drift')
                    verify_manifest(receipt['outputs']); completed.append(row); continue
                if (folder / 'active/commit.json').exists():
                    engine, _ = load(folder / 'active')
                    if engine.row != row or engine.agents.root != spec['seeds']['policy_root'] or engine.recipe != spec['recipe']:
                        raise ValueError('resume task identity mismatch')
                else:
                    engine = build(row, spec['seeds']['policy_root'], spec)
                    initialize_tracking(engine)
                    engine.start(spec['seeds']['train_physical'][0], split='v3_preview_train')
                    commit(engine, folder, binding, root, 'initial')
                ensure_validation(engine, folder, spec) if engine.controlled == 0 else None
                while True:
                    if interruption['requested']: raise KeyboardInterrupt('graceful stop at safe boundary')
                    if engine.har_remaining:
                        safe_point = False
                        engine.drain_har(1000)
                        safe_point = True
                        commit(engine, folder, binding, root, 'HAR_1000_individual_updates')
                        publish(root, engine, 'HAR', completed, time.perf_counter()-started)
                        continue
                    if engine.t == engine.slots:
                        if not any(e['seed'] == engine.physical_seed for e in engine.preview['episodes']):
                            engine.preview['episodes'].append({'seed': engine.physical_seed,
                                'controlled_end': engine.controlled, 'physical_hash': engine.physical_hash,
                                'control_cap_hash': engine.control_cap_hash, 'counters': engine.total.export()})
                        snapshot(engine, folder)
                        publish(root, engine, 'validation', completed, time.perf_counter()-started)
                        ensure_validation(engine, folder, spec)
                        commit(engine, folder, binding, root, 'validated_episode_boundary')
                        render(root)
                        if engine.controlled == 20000: break
                        if engine.controlled > 20000: raise AssertionError('20k manual endpoint exceeded')
                        engine.start(spec['seeds']['train_physical'][engine.controlled//5000], split='v3_preview_train')
                    safe_point = False
                    training_step(engine)
                    safe_point = True
                    if engine.t == engine.slots:
                        commit(engine, folder, binding, root, 'physical_episode_boundary')
                    if engine.controlled and engine.controlled % 500 == 0 and engine.t > engine.passive:
                        snapshot(engine, folder)
                        publish(root, engine, 'training', completed, time.perf_counter()-started)
                snapshot(engine, folder)
                from ..r5c1_framework_v1.protocol import ROOT
                required = [folder / 'active/commit.json', folder / 'training_snapshot.json']
                latest = read(folder / 'active/commit.json')
                required += [folder / 'active' / latest['payload'], folder / 'active' / latest['ledger']]
                required += list((folder / 'validation').glob('s*/*.json'))
                outputs = {p.relative_to(ROOT).as_posix(): sha(p) for p in required}
                write(folder / 'preview_complete.json', {'row': row, 'controlled': 20000, 'sources': binding, 'outputs': outputs})
                completed.append(row); publish(root, engine, 'row_complete', completed, time.perf_counter()-started)
                engine = None; gc.collect()
            summary = render(root)
            snapshots = [read(root / 'tasks' / r / 'training_snapshot.json') for r in ROWS]
            assert all(s['controlled'] == 20000 and s['training_physical_slots'] == 20800 and s['training_passive_slots'] == 800 for s in snapshots)
            assert summary['validation_records'] == 20
            records = [read(p) for p in (root / 'tasks').glob('*/validation/s*/*.json')]
            for checkpoint in [0, 5000, 10000, 15000, 20000]:
                selected = [r for r in records if r['checkpoint'] == checkpoint]
                assert len(selected) == 4 and len({r['physical_hash'] for r in selected}) == 1
                assert len({r['control_cap_hash'] for r in selected if r['row'].startswith('B')}) == 1
            verify_manifest(binding)
            write(root / 'preview_20k_complete.json', {'passed': True, 'completed_rows': ROWS, 'sources': binding,
                  'controlled_per_row': 20000, 'logical_physical_slots': 143200, 'validation_records': 20,
                  'endpoint_test_opened': False, 'automatic_continuation': False, 'training_repeats': 1,
                  'convergence_or_superiority_claim': False, 'wall_seconds_last_session': time.perf_counter()-started})
            publish(root, None, 'complete_20k_stop', completed, time.perf_counter()-started)
        except BaseException as exc:
            if engine is not None and folder is not None and safe_point:
                commit(engine, folder, binding, root, 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'error')
                snapshot(engine, folder)
                publish(root, engine, 'interrupted_resume_same_command' if isinstance(exc, KeyboardInterrupt) else 'error', completed, time.perf_counter()-started)
            elif engine is not None:
                publish(root, engine, 'error_last_safe_checkpoint_preserved', completed, time.perf_counter()-started)
            write(root / 'last_error.json', {'type': type(exc).__name__, 'message': str(exc), 'traceback': traceback.format_exc()})
            raise
