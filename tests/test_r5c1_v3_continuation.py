"""Operational failure boundaries; scientific update cores remain frozen."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch
import pytest
from cvn_rl.experiments.r5c1_framework_v3_continue.runner import copy_verified, start_next_episode, collect_episode, ensure_validation, preserve_milestone
from cvn_rl.experiments.r5c1_framework_v3_continue.monitor import status


def test_inherited_copy_rejects_a_conflicting_file(tmp_path):
    source, target = tmp_path / 'old.json', tmp_path / 'new.json'
    source.write_text('original', encoding='utf-8')
    copy_verified(source, target); copy_verified(source, target)
    target.write_text('another user change', encoding='utf-8')
    with pytest.raises(ValueError, match='conflicting'): copy_verified(source, target)
    assert target.read_text(encoding='utf-8') == 'another user change'


def test_next_episode_uses_fifth_seed_without_resetting_controlled_clock():
    engine = SimpleNamespace(controlled=20000, t=5200, slots=5200, har_remaining=0, start=Mock())
    base = {'seeds': {'train_physical': [11, 12, 13, 14, 15, 16]}}
    start_next_episode(engine, base)
    engine.start.assert_called_once_with(15, split='v3_preview_train')
    assert engine.controlled == 20000
    engine.har_remaining = 1
    with pytest.raises(ValueError): start_next_episode(engine, base)
    engine.har_remaining = 0; engine.controlled = 30000
    with pytest.raises(ValueError): start_next_episode(engine, base)


def test_missing_20k_validation_is_never_rerun(tmp_path):
    engine = SimpleNamespace(controlled=20000, policy_hash=lambda: 'parent')
    base = {'evaluation': {'validation_seeds': [66224001], 'validation_score': 2500}}
    with patch('cvn_rl.experiments.r5c1_framework_v3_continue.runner.evaluate') as evaluate:
        with pytest.raises(ValueError, match='never rerun'): ensure_validation(engine, tmp_path, base)
        evaluate.assert_not_called()


def test_har_must_finish_before_archiving_episode():
    engine = SimpleNamespace(t=5200, slots=5200, har_remaining=1)
    with pytest.raises(ValueError, match='HAR'): collect_episode(engine)


def test_monitor_counts_only_added_work_and_does_not_import_torch(tmp_path):
    path = tmp_path / 'progress.json'
    path.write_text(json.dumps({'phase': 'training', 'pid': 2147483647,
        'row_controlled': {'A1': 25000, 'A2': 20000, 'B1': 20000, 'B2': 20000}}), encoding='utf-8')
    result = status(tmp_path)
    assert result['new_work_fraction'] == .125 and not result['pid_alive']
    code = "import runpy,sys; sys.argv=['scripts/r5c1_continue_v3_to30k.py','status','--json']; runpy.run_path(sys.argv[0],run_name='__main__'); assert 'torch' not in sys.modules"
    p = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr


def test_cli_rejects_unregistered_training_budget():
    p = subprocess.run([sys.executable, 'scripts/r5c1_continue_v3_to30k.py', 'run', '--until', '80000'], capture_output=True, text=True)
    assert p.returncode == 2 and 'invalid choice' in p.stderr


def test_valid_milestone_survives_a_new_active_checkpoint_generation(tmp_path):
    from cvn_rl.experiments.r5c1_framework_v1.protocol import sha
    active = tmp_path / 'active'; active.mkdir()
    engine = SimpleNamespace(controlled=25000, t=5200, slots=5200, har_remaining=0, policy_hash=lambda: 'same-policy')
    def generation(n):
        payload = active / f'state_{n}.pkl'; payload.write_bytes(f'payload {n}'.encode())
        ledger = active / f'ledger_{n}.json'; ledger.write_text(json.dumps({'controlled': 25000}), encoding='utf-8')
        meta = {'sources': {'frozen': 'source'}, 'payload': payload.name, 'payload_sha256': sha(payload),
                'ledger': ledger.name, 'ledger_sha256': sha(ledger)}
        (active / 'commit.json').write_text(json.dumps(meta), encoding='utf-8')
    generation(1); preserve_milestone(tmp_path, engine)
    before = (tmp_path / 'milestones/s25000/commit.json').read_bytes()
    generation(2); preserve_milestone(tmp_path, engine)
    assert (tmp_path / 'milestones/s25000/commit.json').read_bytes() == before


def test_short_technical_probe_cannot_be_joined_to_learning_curve():
    from cvn_rl.experiments.r5c1_framework_v3_continue.reporting import learning_records
    original = {'kind': 'validation', 'seed': 66224001, 'score': {'slots': 2500}}
    short = {'kind': 'technical_validation', 'seed': 66229111, 'score': {'slots': 64}}
    assert learning_records([original, short], technical=True) == [original]
    with pytest.raises(ValueError, match='mixed'): learning_records([original, short])


def test_evidence_excludes_private_scratch_and_still_detects_artifact_tampering(tmp_path):
    from cvn_rl.experiments.r5c1_framework_v3_continue.preflight import persistent_evidence
    from cvn_rl.experiments.r5c1_framework_v1.sources import verify_manifest
    from cvn_rl.experiments.r5c1_framework_v1.protocol import ROOT
    for name in ['protocol.json', 'unit_tests.xml', 'unit_tests.log']:
        (tmp_path / name).write_text('{}', encoding='utf-8')
    for row in ['A1', 'A2', 'B1', 'B2']:
        folder = tmp_path / 'tasks' / row; active = folder / 'active'; active.mkdir(parents=True)
        for name in ['parent_import.json', 'training_snapshot.json', 'technical_receipt.json']:
            (folder / name).write_text('{}', encoding='utf-8')
        (active / 'commit.json').write_text(json.dumps({'payload': 'state_1.pkl', 'ledger': 'ledger_1.json'}), encoding='utf-8')
        (active / 'state_1.pkl').write_bytes(b'committed checkpoint')
        (active / 'ledger_1.json').write_text('{}', encoding='utf-8')
    reports = tmp_path / 'reports'; reports.mkdir()
    for name in ['validation_curves.png', 'validation_curves.svg', 'diagnostics.png', 'diagnostics.svg',
                 'validation_summary.csv', 'raw_counts.csv']:
        (reports / name).write_bytes(b'persisted evidence')
    private = tmp_path / 'pytest_tmp'; private.mkdir()
    (private / 'new.json').write_text('private scratch', encoding='utf-8')
    # A recursive scan would reach private ACLs in the actual user terminal.
    with patch.object(Path, 'rglob', side_effect=AssertionError('recursive scratch traversal')):
        evidence = persistent_evidence(tmp_path)
    assert all('pytest_tmp' not in Path(p).relative_to(tmp_path.relative_to(ROOT)).parts for p in evidence)
    verify_manifest(evidence)
    (reports / 'raw_counts.csv').write_bytes(b'changed result')
    with pytest.raises(ValueError, match='drift'): verify_manifest(evidence)
