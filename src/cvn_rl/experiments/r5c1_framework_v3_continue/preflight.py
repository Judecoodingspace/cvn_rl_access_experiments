"""Short real recovery probes on copies of the four completed 20k states."""
import gc
from pathlib import Path
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from ..r5c1_framework_v1.protocol import ROOT, sha, read, tree_hash, runtime
from ..r5c1_framework_v1.runner import writer
from ..r5c1_framework_v1.checkpoint import load
from ..r5c1_framework_v1.cost import check_resources
from ..r5c1_framework_v1.preflight import learner_report
from ..r5c1_framework_v3.preflight import state_hash, finite
from ..r5c1_framework_v3.runner import training_step, snapshot, commit
from .protocol import PARENT, RUN_ROOT, SPEC, TECH_ROOT, PROOF, ROWS, specification, sources, parent_inputs, write
from .runner import inherit_histories, import_parent, start_next_episode, ensure_validation
from .reporting import render


def parent_fingerprint():
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in PARENT.rglob('*') if p.is_file()}


def persistent_evidence(root):
    """Explicit retained artifacts only; never traverse private test scratch."""
    root = Path(root)
    paths = [root / name for name in ['protocol.json', 'unit_tests.xml', 'unit_tests.log']]
    for row in ROWS:
        folder = root / 'tasks' / row
        paths += [folder / name for name in ['parent_import.json', 'training_snapshot.json', 'technical_receipt.json']]
        active = folder / 'active'
        pointer = read(active / 'commit.json')
        for key in ['payload', 'ledger']:
            if Path(pointer[key]).name != pointer[key]:
                raise ValueError('preflight evidence pointer must be a local filename')
        paths += [active / 'commit.json', active / pointer['payload'], active / pointer['ledger']]
        paths += list(active.glob('ledger_*.json'))
        paths += list((folder / 'checkpoint_receipts').glob('*.json'))
        paths += list((folder / 'validation').glob('s*/*.json'))
    paths += [root / 'reports' / name for name in ['validation_curves.png', 'validation_curves.svg',
              'diagnostics.png', 'diagnostics.svg', 'validation_summary.csv', 'raw_counts.csv']]
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(set(paths))}


def preflight():
    runtime(); plan, base = specification(); binding = sources(); parents = parent_inputs()
    before = parent_fingerprint(); manual_existed = RUN_ROOT.exists()
    if manual_existed: raise ValueError('preparation preflight must precede the manual continuation')
    root = TECH_ROOT / time.strftime('%Y%m%d_%H%M%S')
    root.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter(); receipts = []
    with writer(TECH_ROOT):
        try:
            write(root / 'protocol.json', {'purpose': 'technical_copies_only', 'sources': binding,
                  'parent_inputs': parents, 'new_manual_training_started': False,
                  'short_probe_active_per_copy': 40, 'technical_validation_seed': 66229111,
                  'technical_validation_score': 64, 'new_HAR_scheduler_override': False,
                  'B1_mid_HAR_probe': 'injected technical cursor for a 100-update-per-VT block; not a real completed episode'})
            junit = root / 'unit_tests.xml'
            # pytest deliberately makes its scratch private to the creating user.
            # Keep that scratch outside the retained, user-launchable evidence tree.
            pytest_scratch = TECH_ROOT.parent / 'r5c1_v3_to30k_pytest_private_20261022' / root.name
            pytest_scratch.parent.mkdir(parents=True, exist_ok=True)
            result = subprocess.run([sys.executable, '-m', 'pytest', '-q', 'tests/test_r5c1_v3_continuation.py',
                                     f'--junitxml={junit}', f'--basetemp={pytest_scratch}'], cwd=ROOT, capture_output=True, text=True)
            (root / 'unit_tests.log').write_text(result.stdout+result.stderr, encoding='utf-8')
            if result.returncode: raise AssertionError('targeted tests failed; see unit_tests.log')
            suite = next(ET.parse(junit).getroot().iter('testsuite'))
            assert int(suite.attrib['tests']) == 9 and int(suite.attrib['errors']) == int(suite.attrib['failures']) == 0
            inherit_histories(root)
            assert len(list((root / 'tasks').glob('*/validation/s*/*.json'))) == 20
            for row in ROWS:
                folder = root / 'tasks' / row
                print(f'PREFLIGHT {row}: import actual 20k checkpoint; original files read only', flush=True)
                engine = import_parent(row, folder, root, binding, base)
                previous_slot_seconds = engine.preview['slot_wall_seconds']
                initial_learners = learner_report(engine)
                restored, _ = load(folder / 'active')
                assert engine.controlled == restored.controlled == 20000
                start_next_episode(engine, base); start_next_episode(restored, base)
                assert engine.physical_seed == base['seeds']['train_physical'][4]
                first = [training_step(engine) for _ in range(224)]
                second = [training_step(restored) for _ in range(224)]
                assert tree_hash(first) == tree_hash(second) and state_hash(engine) == state_hash(restored)
                assert engine.controlled == 20024
                del first, second, restored; gc.collect()
                commit(engine, folder, binding, root, 'technical_mid_episode_pending_transition')
                restored, _ = load(folder / 'active')
                first = [training_step(engine) for _ in range(16)]
                second = [training_step(restored) for _ in range(16)]
                assert tree_hash(first) == tree_hash(second) and state_hash(engine) == state_hash(restored)
                assert engine.controlled == 20040 and any(p is not None for p in engine.pending)
                del first, second, restored; gc.collect()
                finite(engine)
                after_learners = learner_report(engine)
                key = 'q_updates' if row == 'A1' else 'DDPG_updates' if row == 'B1' else 'updates'
                assert all(a[key] > b[key] for a, b in zip(after_learners, initial_learners))
                snapshot(engine, folder)
                ensure_validation(engine, folder, base, technical=True)
                har_exact = None
                if row == 'B1':
                    # Technical-only cursor injection exercises persistence inside an HAR block.
                    # This branch never supplies a model to the manual continuation.
                    engine.har_target = 100; engine.har_remaining = 1000
                    engine.drain_har(100)
                    commit(engine, folder, binding, root, 'technical_injected_mid_HAR')
                    restored, _ = load(folder / 'active')
                    engine.drain_har(8); restored.drain_har(8)
                    assert state_hash(engine) == state_hash(restored)
                    har_exact = True
                    del restored; gc.collect()
                receipt = {'row': row, 'inherited_controlled': 20000, 'controlled_after_probe': 20040,
                           'full_20k_boundary_next_224_physical_slots_exact': True,
                           'pending_transition_next_16_physical_slots_exact': True,
                           'next_seed_is_fifth_registered_training_seed': True,
                           'initial_learners': initial_learners, 'after_short_probe_learners': after_learners,
                           'one_copy_240_physical_step_seconds': engine.preview['slot_wall_seconds']-previous_slot_seconds,
                           'actual_neural_updates': True, 'technical_evaluation_parent_unchanged': True,
                           'injected_B1_mid_HAR_next_8_updates_exact': har_exact,
                           'resources': check_resources(root)}
                receipts.append(receipt); write(folder / 'technical_receipt.json', receipt)
                print(f'PREFLIGHT {row}: PASSED', flush=True)
                del engine; gc.collect()
            plot = render(root, technical=True)
            assert plot['validation_records'] == 24 and plot['learning_curve_records'] == 20
            validation = [read(p) for p in (root / 'tasks').glob('*/validation/s20040/66229111.json')]
            assert len(validation) == 4 and len({v['physical_hash'] for v in validation}) == 1
            assert len({v['control_cap_hash'] for v in validation if v['row'].startswith('B')}) == 1
            assert parent_fingerprint() == before and not RUN_ROOT.exists()
            assert sources() == binding and parent_inputs() == parents
            evidence = persistent_evidence(root)
            proof = {'schema': 'r5c1_v3_to30k_preflight', 'passed': True, 'sources': binding,
                     'parent_inputs': parents, 'evidence': evidence, 'technical_root': str(root),
                     'evidence_scope': 'persistent_artifacts_only_v1',
                     'receipts': receipts, 'unit_tests_passed': 9, 'parent_files_unchanged': len(before),
                     'manual_training_started': False, 'manual_root_created': False, 'endpoint_test_opened': False,
                     'technical_physical_training_steps_including_duplicate_probes': 1920,
                     'technical_controlled_including_duplicate_probes': 320,
                     'technical_validation_physical_steps': 2256,
                     'extra_injected_HAR_individual_updates_including_duplicate': 116,
                     'wall_seconds': time.perf_counter()-started, 'resources': check_resources(root)}
            write(root / 'acceptance.json', proof); write(PROOF, proof)
            return {k: v for k, v in proof.items() if k not in ['sources', 'parent_inputs', 'evidence', 'receipts']}
        except BaseException as exc:
            write(root / 'failure.json', {'type': type(exc).__name__, 'message': str(exc)})
            raise
