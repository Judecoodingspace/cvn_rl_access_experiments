from copy import deepcopy
import numpy as np
import pytest
from cvn_rl.experiments.vt_pu_current_figures_v1.engine import tasks, ROOT
from cvn_rl.experiments.vt_pu_fixed_margin_joint_v1.core import fixed_bundle, FIXED_KAPPA, CAP_KEYS
from cvn_rl.experiments.vt_pu_fixed_margin_joint_v1.engine import CONFIG
from cvn_rl.experiments.vt_pu_robustness_v1.scenarios import world_entry
from cvn_rl.simulation.revision_physics import generate
from cvn_rl.simulation.revision_physics_spec import read_json


def test_authorized_matrix_has_only_150_joint_evaluations():
    c = read_json(CONFIG)
    c['development_seeds'] = [860101, 860113, 860125]
    rows = tasks(dict(config=c, seeds=c['evaluation_seeds']))
    assert len(rows) == len({r['task_id'] for r in rows}) == 150
    assert {r['source_condition'] for r in rows} == {'joint_margin_2','high120_joint_margin_2'}
    assert {r['policy_seed'] for r in rows} == {1,3,5}
    assert all(r['factor'] == 1 for r in rows)
    assert c['fixed_kappa'] == FIXED_KAPPA


@pytest.fixture
def bundle():
    e = read_json(ROOT / 'configs/r2_r05c02_dqi_sensitivity_v2.json')
    e = world_entry(e, dict(speed_kmh=60, changes={}))
    return generate(e, 3301, 30, 10, 'unit-fixed-margin')


def test_fixed_margin_changes_only_cap_without_mutating_source(bundle):
    before = bundle.physical_hash()
    changed, margins = fixed_bundle(bundle, FIXED_KAPPA, 1.)
    assert bundle.physical_hash() == before
    np.testing.assert_array_equal(margins, np.full(bundle.slots, FIXED_KAPPA))
    for key in set(bundle.arrays) - CAP_KEYS:
        assert changed.arrays[key] is bundle.arrays[key]
    expected = np.minimum(1., bundle.arrays['pu_tolerance_mw'][:,None,:] /
                           (FIXED_KAPPA * bundle.arrays['gain_pu_estimated']))
    np.testing.assert_array_equal(changed.arrays['cap_mw'], expected)


def test_cap_does_not_read_truth_or_age_and_is_recomputed_before_clipping(bundle):
    source = deepcopy(bundle)
    source.arrays['gain_pu_estimated'][:] = 1e-12
    source.arrays['cap_mw'][:] = .001
    a, _ = fixed_bundle(source, FIXED_KAPPA, 1.)
    assert (a.arrays['cap_mw'] == 1.).all()
    other = deepcopy(source)
    other.arrays['gain_pu_true'] *= 1000
    other.arrays['cam_source_slot'][:] = 0
    b, _ = fixed_bundle(other, FIXED_KAPPA, 1.)
    np.testing.assert_array_equal(a.arrays['cap_mw'], b.arrays['cap_mw'])


def test_unapproved_margin_and_invalid_estimate_are_rejected(bundle):
    with pytest.raises(ValueError):
        fixed_bundle(bundle, 4., 1.)
    invalid = deepcopy(bundle)
    invalid.arrays['gain_pu_estimated'][0,0,0] = 0
    with pytest.raises(ValueError):
        fixed_bundle(invalid, FIXED_KAPPA, 1.)
