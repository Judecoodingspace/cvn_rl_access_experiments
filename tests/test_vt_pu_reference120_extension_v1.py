from copy import deepcopy
import pytest
from cvn_rl.experiments.vt_pu_reference120_extension_v1.core import POINTS, compare_replay
from cvn_rl.experiments.vt_pu_current_figures_v1.engine import tasks


def test_reference120_only_matrix_preserves_all_policies_and_traces():
    ctx = dict(config=dict(points=POINTS, policy_seeds=[1,3,5], development_seeds=[860101,860113,860125]),
        seeds=list(range(860101,860126)))
    rows = tasks(ctx)
    assert len(rows) == len({r['task_id'] for r in rows}) == 225
    assert {r['source_condition'] for r in rows} == {'high120_reference'}
    assert {r['factor'] for r in rows} == {1,2,4}
    assert {r['policy_seed'] for r in rows} == {1,3,5}


def test_replay_checks_values_and_all_trajectories():
    old = dict(goodput_mbps=10., wall_seconds=1., behavior_hashes=dict(actions='a',service='s',queue='q',reward='r',observations='o',masks='m'),
        executed_action_hash='x',frozen_parameter_hash='w',physical_hash='p')
    new = deepcopy(old);new['wall_seconds']=2.
    assert compare_replay(old,new)==1
    new['goodput_mbps']=11.
    with pytest.raises(AssertionError):compare_replay(old,new)
    new=deepcopy(old);new['behavior_hashes']['masks']='changed'
    with pytest.raises(AssertionError):compare_replay(old,new)


def test_replay_checks_frozen_policy_and_physics_identity():
    old=dict(behavior_hashes={},executed_action_hash='a',frozen_parameter_hash='p',physical_hash='truth')
    for key in ['executed_action_hash','frozen_parameter_hash','physical_hash']:
        new={**old,key:'changed'}
        with pytest.raises(AssertionError):compare_replay(old,new)
