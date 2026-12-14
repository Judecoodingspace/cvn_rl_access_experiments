from pathlib import Path
import numpy as np
import pytest
from cvn_rl.experiments.r5c4_ood_v2 import protocol as p


def test_approved_scope_and_namespaces():
    c=p.context(True)
    assert c['contract']['budget']['logical_cases']==70
    assert not c['root'].is_relative_to(p.ROOT/c['cfg']['output_root'])
    assert len(c['sources'])>20
    assert 0<p.rss_mib()<2048


def test_path_escape_refused(tmp_path):
    c=dict(root=tmp_path)
    with pytest.raises(ValueError): p.inside(c,'../elsewhere')


def test_sealed_bundle_identity_and_corruption(tmp_path):
    c=p.context(True,root_override=tmp_path)
    p.save_bundle(c,'sample',dict(a=np.arange(12,dtype=np.float32).reshape(3,4)),dict(role='technical'))
    a,m=p.load_bundle(c,'sample')
    assert np.array_equal(a['a'],np.arange(12).reshape(3,4)) and not m['research_evidence']
    with pytest.raises(ValueError): p.load_bundle(c|{'preflight':False},'sample')
    path=p.inside(c,'sample/arrays.npz'); path.write_bytes(b'broken')
    with pytest.raises(ValueError,match='damaged'): p.load_bundle(c,'sample')


def test_source_change_is_not_silently_reused(tmp_path):
    source=tmp_path/'source.txt'; source.write_text('before')
    signature={str(source):p.sha(source)}
    p.verify_files(signature)
    source.write_text('after')
    with pytest.raises(ValueError,match='changed'): p.verify_files(signature)


def test_seal_change_refused(tmp_path):
    c=p.context(True,root_override=tmp_path)
    path=tmp_path/'marker.json'; p.seal(c,path,dict(value=1))
    payload=p.read(path); payload['value']=2; p.write(path,payload)
    with pytest.raises(ValueError,match='seal'): p.load_seal(c,path)
