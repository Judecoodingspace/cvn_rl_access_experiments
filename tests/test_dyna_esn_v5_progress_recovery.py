"""Windows sharing reproduction plus bounded recovery and original v5 resume."""
import importlib.util
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import dyna_esn_legacy_append_v5_recover as fix
import pytest


def busy():
    err = PermissionError('injected Windows sharing violation')
    err.winerror = 5
    return err


def test_retry_is_bounded_and_nonsharing_failures_propagate():
    calls = []
    def attempt():
        calls.append(1)
        if len(calls) < 3:
            raise busy()
        return 'ok'
    assert fix.retry(attempt, sleep=lambda _:None, delays=[0,0]) == 'ok'
    assert len(calls) == 3
    with pytest.raises(PermissionError):
        fix.retry(lambda:(_ for _ in ()).throw(busy()), sleep=lambda _:None, delays=[0])
    with pytest.raises(OSError, match='disk full'):
        fix.retry(lambda:(_ for _ in ()).throw(OSError('disk full')), sleep=lambda _:pytest.fail('must not retry'))


def test_only_progress_can_be_nonfatal_and_original_functions_restored(tmp_path, monkeypatch):
    original_write, original_read = fix.base.write_json, fix.base.read_json
    def fail(*args):
        raise busy()
    monkeypatch.setattr(fix.base, 'write_json', fail)
    with fix.progress_io(tmp_path, sleep=lambda _:None, delays=[0]):
        with pytest.warns(RuntimeWarning, match='skipped'):
            fix.base.write_json(tmp_path / 'progress.json', {})
        with pytest.raises(PermissionError):
            fix.base.write_json(tmp_path / 'complete.json', {})
    assert fix.base.write_json is fail and fix.base.read_json is original_read
    monkeypatch.setattr(fix.base, 'write_json', original_write)


@pytest.mark.skipif(os.name != 'nt', reason='real Windows handle sharing test')
def test_real_windows_delete_denial_then_retry_succeeds(tmp_path):
    path = tmp_path / 'progress.json'
    fix.base.write_json(path, {'old':True})
    # Ordinary Python readers deny FILE_SHARE_DELETE and reproduce WinError 5.
    handle = path.open('r', encoding='utf-8')
    pauses = []
    def release(_):
        pauses.append(1)
        handle.close()
    try:
        with fix.progress_io(tmp_path, sleep=release, delays=[0,0]):
            fix.base.write_json(path, {'new':True})
        assert pauses  # A real sharing failure, not just an injected exception.
        assert fix.base.read_json(path) == {'new':True}
    finally:
        handle.close()


@pytest.mark.skipif(os.name != 'nt', reason='real Windows handle sharing test')
def test_new_status_reader_allows_atomic_replace_while_open(tmp_path):
    path = tmp_path / 'progress.json'
    fix.base.write_json(path, {'old':True})
    with fix.shared_reader(path) as stream:
        fix.base.write_json(path, {'new':True})
        assert 'old' in stream.read()
    assert fix.base.read_json(path) == {'new':True}


def test_progress_failure_resume_keeps_first_block_and_completed_tasks(tmp_path, monkeypatch):
    # Reuse the frozen v5 miniature fixture, without modifying its source.
    spec = importlib.util.spec_from_file_location('frozen_v5_test_fixture', ROOT / 'tests/test_dyna_esn_v5.py')
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    engine, ctx = fix.engine, fixture.small_context()
    write, blocked = fix.base.write_json, False
    def initial_progress(row):
        if row['stage'] == 'validation' and row['joint_slots'] == 8:
            raise busy()
        fix.base.write_json(tmp_path / 'progress.json', row)
    with pytest.raises(PermissionError):
        engine.train_task(ctx, tmp_path, 'unit', fixture.case(), 71, progress=initial_progress)
    directory = tmp_path / 'tasks/unit__seed71__dyna_esn_B'
    assert (directory / 'active.pkl.gz').exists()
    calls, real_collect = [], engine.previous.collect_block
    def collect(env, agent, slots):
        calls.append(slots)
        return real_collect(env, agent, slots)
    monkeypatch.setattr(engine.previous, 'collect_block', collect)
    def transient_write(path, value):
        nonlocal blocked
        if Path(path).name == 'progress.json' and not blocked:
            blocked = True
            raise busy()
        return write(path, value)
    monkeypatch.setattr(fix.base, 'write_json', transient_write)
    with fix.progress_io(tmp_path, sleep=lambda _:None, delays=[0,0]):
        resumed = engine.train_task(ctx, tmp_path, 'unit', fixture.case(), 71,
            progress=lambda r:fix.base.write_json(tmp_path / 'progress.json', r))
        assert engine.train_task(ctx, tmp_path, 'unit', fixture.case(), 71) == resumed
    assert calls == [8]  # The already checkpointed first eight slots were not retrained.
    assert resumed['training_joint_slots'] == 16 and blocked
    assert not (directory / 'active.pkl.gz').exists()
    reference = engine.train_task(ctx, tmp_path / 'reference', 'unit', fixture.case(), 71)
    assert resumed['final_parameter_hash'] == reference['final_parameter_hash']
    assert resumed['final_metrics'] == reference['final_metrics']
