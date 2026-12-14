from copy import deepcopy
import numpy as np
import pytest
from cvn_rl.experiments.vt_pu_gain_position120_v1.core import POINTS,perturb
from cvn_rl.experiments.vt_pu_current_figures_v1.engine import tasks,ROOT
from cvn_rl.experiments.vt_pu_robustness_v1.scenarios import world_entry
from cvn_rl.simulation.revision_physics import generate
from cvn_rl.simulation.revision_physics_spec import read_json
from cvn_rl.simulation.revision_scenarios import component_hashes


def test_six_conditions_same_three_policies_and_twentyfive_traces():
    ctx=dict(config=dict(points=POINTS,policy_seeds=[1,3,5],development_seeds=[860101,860113,860125]),seeds=list(range(860101,860126)))
    rows=tasks(ctx)
    assert len(rows)==len({r['task_id'] for r in rows})==450
    assert {r['source_condition'] for r in rows}=={'high120_reference'}
    assert {r['factor'] for r in rows}=={1}
    assert sorted(p['observation_changes']['estimated_gain_bias_db'] for p in POINTS if 'estimated_gain_bias_db' in p['observation_changes'])==[-6,-3,3,6]
    assert sorted(p['observation_changes']['position_error_std_m'] for p in POINTS if 'position_error_std_m' in p['observation_changes'])==[5,20]


@pytest.fixture
def physical():
    entry=world_entry(read_json(ROOT/'configs/r2_r05c02_dqi_sensitivity_v2.json'),dict(speed_kmh=120,changes={}))
    return generate(entry,4421,220,10,'gain-position120-test'),entry


def test_all_perturbations_preserve_truth_and_external_inputs(physical):
    base,entry=physical;before=component_hashes(base)
    zero=perturb(base,entry,{})
    assert zero.physical_hash()==base.physical_hash()
    for point in POINTS:
        changed=perturb(base,entry,point['observation_changes']);after=component_hashes(changed)
        assert after['truth_hash']==before['truth_hash'] and after['exogenous_hash']==before['exogenous_hash']
    assert component_hashes(base)==before


@pytest.mark.parametrize('bias',[-6,-3,3,6])
def test_gain_bias_scale_and_true_gain_does_not_change_decisions(physical,bias):
    base,entry=physical
    zero=perturb(base,entry,{})
    changed=perturb(base,entry,dict(estimated_gain_bias_db=bias))
    np.testing.assert_allclose(changed.arrays['gain_pu_estimated'],zero.arrays['gain_pu_estimated']*10**(bias/10),rtol=1e-14)
    other=deepcopy(base);other.arrays['gain_pu_true']*=100
    altered=perturb(other,entry,dict(estimated_gain_bias_db=bias))
    np.testing.assert_array_equal(changed.arrays['cap_mw'],altered.arrays['cap_mw'])


def test_position_error_bound_hold_and_deterministic_replay(physical):
    base,entry=physical
    point=dict(position_error_std_m=20)
    first=perturb(base,entry,point);second=perturb(base,entry,point)
    assert first.physical_hash()==second.physical_hash()
    sources=first.arrays['cam_source_slot']
    error=first.arrays['reported_position_m'][:,:,:2]-base.arrays['position_m'][sources,:,:2]
    assert np.abs(error).max()<=np.sqrt(3)*20+1e-12
    for t in range(1,len(sources)):
        if sources[t]==sources[t-1]:np.testing.assert_array_equal(error[t],error[t-1])
    with pytest.raises(ValueError):perturb(base,entry,dict(speed_kmh=60))
