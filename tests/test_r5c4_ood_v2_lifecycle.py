import numpy as np
import pytest
from cvn_rl.experiments.r5c4_ood_v2 import lifecycle as l,reporting
from cvn_rl.experiments.r5c4_ood_v2.protocol import context,inside,writer


def test_matrix_and_unique_owner_budgets():
    c=context(True)
    assert len(l.task_list(c))==16
    assert len({l.owner(case,seed,'dqi') for case,seed in l.task_list(c)})==9
    assert len({l.owner(case,seed,'occupancy') for case,seed in l.task_list(c)})==7
    formal=l.task_list(c|{'preflight':False})
    assert len(formal)==70
    assert len({l.owner(case,seed,'dqi') for case,seed in formal})==35
    assert len({l.owner(case,seed,'occupancy') for case,seed in formal})==25


def test_component_resume_and_uncommitted_partial(tmp_path):
    c=context(True,root_override=tmp_path); calls=[]
    def build():
        calls.append(1)
        return dict(a=np.arange(3)),dict(owner='technical')
    directory=inside(c,'component'); directory.mkdir(parents=True)
    (directory/'arrays.npz.partial').write_bytes(b'uncommitted')
    a,m=l.cached(c,'component',build)
    b,n=l.cached(c,'component',build)
    assert len(calls)==1 and m['content_hash']==n['content_hash']
    assert np.array_equal(a['a'],b['a'])


def test_writer_lock_and_incomplete_report(tmp_path):
    c=context(True,root_override=tmp_path)
    with writer(c):
        with pytest.raises(OSError):
            with writer(c): pass
        with pytest.raises(ValueError,match='incomplete'): reporting.report(c)
