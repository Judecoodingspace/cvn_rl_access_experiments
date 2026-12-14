"""P6 scheduler and interrupted evaluation counterexamples, without large training."""
import copy
import pytest
from cvn_rl.experiments.r5c1_framework_v1 import protocol as p
from cvn_rl.experiments.r5c1_framework_v1.engine import Engine
from cvn_rl.experiments.r5c1_framework_v1.preflight import state_hash
from cvn_rl.experiments.r5c1_framework_v1.runner import ensure_evaluation
from test_r5c1_framework_core import guidance


@pytest.fixture(scope='session',autouse=True)
def cpu_preflight():
    p.runtime()


@pytest.mark.parametrize('prior,target',[(4999,1000),(9999,100)])
def test_actual_terminal_schedules_initial_and_subsequent_HAR(prior,target):
    e=Engine('B1',65105001,guidance('B1'),10.)
    e.start(65105001,201,200)
    e.controlled=prior; e.run()
    assert e.har_target==target and e.har_remaining==10*target
    assert all(item is None for item in e.pending)


def test_missing_evaluation_writes_only_missing_episode_and_validates_parent(tmp_path,monkeypatch):
    from cvn_rl.experiments.r5c1_framework_v1 import runner
    e=Engine('A2',65105001,guidance('A2'),10.)
    e.start(65105001,203); e.run()
    calls=[]; original=runner.evaluate
    def tracked(parent,physical_seed,slots):
        calls.append(physical_seed)
        if physical_seed==65105002 and calls.count(physical_seed)==1:
            raise RuntimeError('technical interrupted episode before commit')
        return original(parent,physical_seed,slots)
    monkeypatch.setattr(runner,'evaluate',tracked)
    with pytest.raises(RuntimeError,match='interrupted'):
        ensure_evaluation(e,tmp_path,'technical',[65105001,65105002],2,0)
    first=tmp_path/'technical/s3/65105001.json'
    stamp=first.stat().st_mtime_ns
    before=state_hash(e)
    ensure_evaluation(e,tmp_path,'technical',[65105001,65105002],2,0)
    assert calls==[65105001,65105002,65105002]
    assert first.stat().st_mtime_ns==stamp and state_hash(e)==before
    bad=copy.deepcopy(p.read(first)); bad['parent_hash']='wrong'
    p.write(first,bad)
    with pytest.raises(ValueError,match='different parent'):
        ensure_evaluation(e,tmp_path,'technical',[65105001],2,0)
