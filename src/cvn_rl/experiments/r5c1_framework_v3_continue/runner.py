"""Incremental manual training; original v3 engine, learners and clocks retained."""
import gc
import os
from pathlib import Path
import shutil
import time
import traceback
from ..r5c1_framework_v1.protocol import ROOT, read, sha, runtime
from ..r5c1_framework_v1.runner import writer
from ..r5c1_framework_v1.checkpoint import load
from ..r5c1_framework_v1.cost import check_resources
from ..r5c1_framework_v1.sources import verify_manifest
from ..r5c1_framework_v3.runner import training_step, snapshot, commit, defer_interrupts
from ..r5c1_framework_v3.engine import evaluate, frozen_weights
from .protocol import PARENT, BASE_SPEC, SPEC, PROOF, RUN_ROOT, ROWS, START, TARGET, specification, sources, parent_inputs, write
from .reporting import render


def copy_verified(source, destination):
    """Idempotent atomic copy; an existing different file is a real conflict."""
    source, destination = Path(source), Path(destination)
    expected = sha(source)
    if destination.exists():
        if sha(destination) != expected: raise ValueError(f'conflicting inherited/milestone file: {destination}')
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix+'.partial')
    shutil.copy2(source, temporary)
    if sha(temporary) != expected: raise ValueError('copy checksum mismatch')
    os.replace(temporary, destination)


def inherit_histories(root):
    for row in ROWS:
        original, target = PARENT / 'tasks' / row, Path(root) / 'tasks' / row
        for p in (original / 'validation').glob('s*/*.json'):
            copy_verified(p, target / p.relative_to(original))
        if not (target / 'training_snapshot.json').exists():
            copy_verified(original / 'training_snapshot.json', target / 'training_snapshot.json')


def import_parent(row, folder, root, binding, base):
    engine, meta = load(PARENT / 'tasks' / row / 'active')
    if (engine.row != row or engine.controlled != START or engine.har_remaining or engine.t != engine.slots or
        engine.recipe != base['recipe'] or engine.agents.root != base['seeds']['policy_root'] or
        len(engine.preview['episodes']) != 4 or any(p is not None for p in engine.pending)):
        raise ValueError('parent engine identity/boundary mismatch')
    if frozen_weights(engine) != read(PARENT / 'tasks' / row / 'training_snapshot.json')['weights']:
        raise ValueError('parent weights differ from completed snapshot')
    write(folder / 'parent_import.json', {'parent_root': str(PARENT), 'controlled': START,
          'payload_sha256': meta['payload_sha256'], 'policy_hash': engine.policy_hash(),
          'full_state_loaded': True, 'weights_reinitialized': False, 'recipe_changed': False})
    commit(engine, folder, binding, root, 'import_complete_parent_20k_state')
    return engine


def start_next_episode(engine, base, target=TARGET):
    if engine.controlled >= target or engine.t != engine.slots or engine.har_remaining:
        raise ValueError('next episode requires an unfinished settled episode boundary')
    if engine.controlled % 5000:
        raise ValueError('training episode clock is not a multiple of 5000')
    engine.start(base['seeds']['train_physical'][engine.controlled//5000], split='v3_preview_train')


def ensure_validation(engine, folder, base, technical=False):
    seed = 66229111 if technical else base['evaluation']['validation_seeds'][0]
    score_slots = 64 if technical else base['evaluation']['validation_score']
    target = folder / 'validation' / f's{engine.controlled}' / f'{seed}.json'
    identity = engine.policy_hash()
    if target.exists():
        existing = read(target)
        if existing['parent_hash'] != identity or existing['spec_sha256'] != sha(BASE_SPEC):
            raise ValueError('validation parent/scientific spec mismatch')
        if engine.controlled > START and existing.get('continuation_spec_sha256') != sha(SPEC):
            raise ValueError('new validation belongs to a different continuation')
        return
    if not technical and engine.controlled <= START:
        raise ValueError('original validation must be inherited, never rerun')
    if not technical and engine.controlled not in [25000, TARGET]:
        raise ValueError('new validation is only registered at 25k/30k')
    started = time.perf_counter()
    result = evaluate(engine, seed, score_slots)
    result.update(parent_hash=identity, spec_sha256=sha(BASE_SPEC), continuation_spec_sha256=sha(SPEC),
                  kind='technical_validation' if technical else 'validation', research_evidence=False,
                  training_repeats=1, wall_seconds=time.perf_counter()-started)
    write(target, result)


def preserve_milestone(folder, engine):
    if engine.controlled not in [25000, TARGET] or engine.har_remaining or engine.t != engine.slots:
        raise ValueError('milestone must be a settled 25k/30k boundary')
    original, target = folder / 'active', folder / 'milestones' / f's{engine.controlled}'
    meta = read(original / 'commit.json')
    if (target / 'commit.json').exists():
        saved = read(target / 'commit.json')
        if (saved['sources'] != meta['sources'] or sha(target / saved['payload']) != saved['payload_sha256'] or
            sha(target / saved['ledger']) != saved['ledger_sha256'] or
            read(target / saved['ledger'])['controlled'] != engine.controlled):
            raise ValueError('existing milestone is corrupted or belongs to another run')
        if (target / 'milestone.json').exists():
            receipt = read(target / 'milestone.json')
            if receipt['policy_hash'] != engine.policy_hash(): raise ValueError('milestone policy mismatch')
            return
        # Recovery after the complete pointer was copied but before the receipt.
        meta = saved
    else:
        for name in [meta['payload'], meta['ledger'], 'commit.json']:
            copy_verified(original / name, target / name)
    write(target / 'milestone.json', {'controlled': engine.controlled, 'payload_sha256': meta['payload_sha256'],
                                    'full_resume_state': True, 'policy_hash': engine.policy_hash()})


def publish(root, engine, phase, completed, session_started, prior_elapsed=0.):
    counts = {row: (read(root / 'tasks' / row / 'training_snapshot.json')['controlled']
                    if (root / 'tasks' / row / 'training_snapshot.json').exists() else START) for row in ROWS}
    if engine is not None: counts[engine.row] = engine.controlled
    elapsed = time.perf_counter()-session_started
    value = {'schema': 'r5c1_v3_continuation_progress', 'phase': phase, 'pid': os.getpid(),
             'time_local': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'row': engine.row if engine else None,
             'controlled': engine.controlled if engine else None, 'HAR_remaining': engine.har_remaining if engine else 0,
             'row_controlled': counts, 'start_per_row': START, 'target_per_row': TARGET,
             'completed_rows': completed, 'elapsed_seconds_this_session': elapsed,
             'elapsed_total_seconds': prior_elapsed+elapsed, 'resources': check_resources(root),
             'training_repeats': 1, 'automatic_beyond_30k': False, 'parent_root': str(PARENT)}
    write(root / 'progress.json', value)
    print(f"{value['time_local']} {phase}: {value['row']} {value['controlled']}/30000 HAR={value['HAR_remaining']} completed={','.join(completed)}", flush=True)


def collect_episode(engine):
    if engine.t != engine.slots or engine.har_remaining:
        raise ValueError('episode cannot be published before physical/HAR work completes')
    if not any(e['seed'] == engine.physical_seed for e in engine.preview['episodes']):
        engine.preview['episodes'].append({'seed': engine.physical_seed, 'controlled_end': engine.controlled,
            'physical_hash': engine.physical_hash, 'control_cap_hash': engine.control_cap_hash,
            'counters': engine.total.export()})


def row_complete(engine, folder, binding):
    snapshot(engine, folder)
    meta = read(folder / 'active/commit.json')
    required = [folder / 'active/commit.json', folder / 'active' / meta['payload'],
                folder / 'active' / meta['ledger'], folder / 'training_snapshot.json', folder / 'parent_import.json']
    required += list((folder / 'validation').glob('s*/*.json'))
    required += [p for p in (folder / 'milestones').rglob('*') if p.is_file()]
    outputs = {p.relative_to(ROOT).as_posix(): sha(p) for p in required}
    write(folder / 'continuation_complete.json', {'row': engine.row, 'controlled': TARGET,
          'sources': binding, 'outputs': outputs, 'new_controlled': TARGET-START})


def verify_completed_row(folder, binding):
    receipt = read(folder / 'continuation_complete.json')
    if receipt['controlled'] != TARGET or receipt['sources'] != binding:
        raise ValueError('completed continuation identity mismatch')
    verify_manifest(receipt['outputs'])


def run():
    runtime(); plan, base = specification(); binding = sources(); parents = parent_inputs()
    proof = read(PROOF)
    if (not proof.get('passed') or proof.get('evidence_scope') != 'persistent_artifacts_only_v1' or
        proof['sources'] != binding or proof['parent_inputs'] != parents):
        raise ValueError('matching continuation Preflight is required')
    verify_manifest(proof['evidence'])
    root = RUN_ROOT; started = time.perf_counter(); engine = None; folder = None; completed = []
    safe_point = True
    with writer(root), defer_interrupts() as interruption:
        manifest_path = root / 'run_manifest.json'
        if manifest_path.exists():
            old = read(manifest_path)
            if old['sources'] != binding or old['parent_inputs'] != parents:
                raise ValueError('continuation source/parent drift')
        else:
            write(manifest_path, {'schema': 'r5c1_v3_manual_continuation', 'sources': binding, 'parent_inputs': parents,
                  'parent_root': str(PARENT), 'spec_sha256': sha(SPEC), 'base_spec_sha256': sha(BASE_SPEC),
                  'preflight_sha256': sha(PROOF), 'created_local': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                  'start': START, 'target': TARGET, 'training_repeats': 1, 'method_changes': [],
                  'formal_release': False, 'expected_new_physical_slots': 65600, 'expected_cumulative_physical_slots': 208800})
        prior_elapsed = read(root / 'progress.json').get('elapsed_total_seconds', 0.) if (root / 'progress.json').exists() else 0.
        if (root / 'continuation_30k_complete.json').exists():
            done = read(root / 'continuation_30k_complete.json')
            if not done.get('passed') or done['sources'] != binding or done['parent_inputs'] != parents:
                raise ValueError('continuation completion receipt changed')
            for row in ROWS: verify_completed_row(root / 'tasks' / row, binding)
            print('All four rows already reached 30k; no training repeated.', flush=True)
            return {'already_complete': True, 'target': TARGET}
        inherit_histories(root)
        publish(root, None, 'loading_parent_or_resume', completed, started, prior_elapsed)
        try:
            for row in ROWS:
                folder = root / 'tasks' / row
                if (folder / 'continuation_complete.json').exists():
                    verify_completed_row(folder, binding); completed.append(row); continue
                if (folder / 'active/commit.json').exists():
                    engine, meta = load(folder / 'active')
                    if meta['sources'] != binding or engine.row != row or engine.recipe != base['recipe'] or not START <= engine.controlled <= TARGET:
                        raise ValueError('resumed continuation identity mismatch')
                else:
                    engine = import_parent(row, folder, root, binding, base)
                publish(root, engine, 'resumed_full_state', completed, started, prior_elapsed)
                while True:
                    if interruption['requested']: raise KeyboardInterrupt('safe continuation pause')
                    if engine.har_remaining:
                        safe_point = False
                        engine.drain_har(1000)
                        safe_point = True
                        commit(engine, folder, binding, root, 'HAR_1000_individual_updates')
                        publish(root, engine, 'HAR', completed, started, prior_elapsed)
                        continue
                    if engine.t == engine.slots:
                        collect_episode(engine)
                        if engine.controlled > START:
                            snapshot(engine, folder)
                            publish(root, engine, 'validation', completed, started, prior_elapsed)
                            ensure_validation(engine, folder, base)
                            commit(engine, folder, binding, root, 'validated_episode_boundary')
                            preserve_milestone(folder, engine)
                            render(root)
                        else:
                            ensure_validation(engine, folder, base)  # Checks the inherited record; no reevaluation.
                        if engine.controlled == TARGET: break
                        start_next_episode(engine, base)
                    safe_point = False
                    training_step(engine)
                    safe_point = True
                    if engine.t == engine.slots or (engine.controlled % 500 == 0 and engine.t > engine.passive):
                        commit(engine, folder, binding, root, 'physical_boundary_or_500_slot_recovery')
                        snapshot(engine, folder)
                        publish(root, engine, 'training', completed, started, prior_elapsed)
                row_complete(engine, folder, binding)
                completed.append(row); publish(root, engine, 'row_complete', completed, started, prior_elapsed)
                engine = None; gc.collect()
            summary = render(root)
            snapshots = [read(root / 'tasks' / r / 'training_snapshot.json') for r in ROWS]
            assert all(s['controlled'] == TARGET and s['training_physical_slots'] == 31200 and
                       s['training_passive_slots'] == 1200 and len(s['episodes']) == 6 and len(s['training_windows']) == 60 for s in snapshots)
            assert summary['validation_records'] == 28
            records = [read(p) for p in (root / 'tasks').glob('*/validation/s*/*.json')]
            for point in range(0, TARGET+1, 5000):
                selected = [r for r in records if r['checkpoint'] == point]
                assert len(selected) == 4 and len({r['physical_hash'] for r in selected}) == 1
                assert len({r['control_cap_hash'] for r in selected if r['row'].startswith('B')}) == 1
            for episode in range(6):
                assert len({s['episodes'][episode]['physical_hash'] for s in snapshots}) == 1
                assert len({s['episodes'][episode]['control_cap_hash'] for s in snapshots if s['row'].startswith('B')}) == 1
            verify_manifest(binding); verify_manifest(parents)
            write(root / 'continuation_30k_complete.json', {'passed': True, 'sources': binding, 'parent_inputs': parents,
                  'completed_rows': ROWS, 'controlled_per_row': TARGET, 'new_controlled_per_row': 10000,
                  'new_training_physical_slots': 41600, 'new_validation_physical_slots': 24000,
                  'new_logical_physical_slots': 65600, 'cumulative_logical_physical_slots': 208800,
                  'validation_records': 28, 'endpoint_test_opened': False, 'training_repeats': 1,
                  'method_changes': [], 'convergence_or_superiority_claim': False, 'automatic_continuation': False})
            publish(root, None, 'complete_30k_stop', completed, started, prior_elapsed)
        except BaseException as exc:
            if engine is not None and folder is not None and safe_point:
                commit(engine, folder, binding, root, 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'error')
                snapshot(engine, folder)
            phase = 'interrupted_resume_same_command' if isinstance(exc, KeyboardInterrupt) else 'error'
            publish(root, engine, phase, completed, started, prior_elapsed)
            write(root / 'last_error.json', {'type': type(exc).__name__, 'message': str(exc), 'safe_point': safe_point,
                                           'traceback': traceback.format_exc()})
            raise
    return {'complete': True, 'target': TARGET, 'output_root': str(root)}
