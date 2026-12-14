"""Recovery guard must distinguish documentary drift from numerical corruption."""
import importlib.util
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('r5c4_finalizer',ROOT/'scripts/finalize_r5c4_predictor_ood_v2.py')
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def source(tmp_path):
    path=tmp_path/'source'; path.write_text('before')
    record=dict(path=str(path),sha256=module.sha(path))
    return path,record


def test_matching_reference_remains_matching(tmp_path):
    path,record=source(tmp_path)
    result=module.audit_references(dict(sources={}),[record])
    assert result['matched_snapshot_files']==1 and not result['drift']


def test_exact_document_drift_is_recorded(tmp_path,monkeypatch):
    path,record=source(tmp_path); path.write_text('after')
    monkeypatch.setattr(module,'CONTEXT_REFERENCES',{path.resolve()})
    result=module.audit_references(dict(sources={}),[record])
    assert result['manuscript_integration_review_required']
    assert result['drift'][0]['actual_sha256']!=record['sha256']
    assert result['drift'][0]['numerical_impact'] is False


def test_execution_dependency_cannot_be_reclassified(tmp_path,monkeypatch):
    path,record=source(tmp_path); path.write_text('after')
    monkeypatch.setattr(module,'CONTEXT_REFERENCES',{path.resolve()})
    with pytest.raises(ValueError,match='execution dependency'):
        module.audit_references(dict(sources={str(path):record['sha256']}),[record])


def test_other_protected_change_still_blocks(tmp_path):
    path,record=source(tmp_path); path.write_text('after')
    with pytest.raises(ValueError,match='protected scientific source'):
        module.audit_references(dict(sources={}),[record])


def test_missing_manuscript_is_not_accepted(tmp_path,monkeypatch):
    path,record=source(tmp_path); path.unlink()
    monkeypatch.setattr(module,'CONTEXT_REFERENCES',{path.resolve()})
    with pytest.raises(ValueError,match='protected scientific source'):
        module.audit_references(dict(sources={}),[record])
