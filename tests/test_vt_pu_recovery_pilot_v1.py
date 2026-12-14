from dataclasses import dataclass
import numpy as np
import pytest

from cvn_rl.experiments.vt_pu_recovery_pilot_v1.theta import (
    causal_markov_theta, replace_theta, unchanged_trace_hash, theta_skill,
)
from cvn_rl.experiments.vt_pu_recovery_pilot_v1.engine import tasks, CONFIG
from cvn_rl.simulation.revision_physics_spec import read_json


def test_declared_balanced_pilot_without_best_seed_selection():
    rows = tasks(read_json(CONFIG))
    assert len(rows) == 54 and len({r['task_id'] for r in rows}) == 54
    for v in ['P0', 'P1', 'P2']:
        for c in ['reference_60', 'joint_margin_2']:
            assert {(r['policy_seed'], r['evaluation_seed']) for r in rows
                    if r['variant_id'] == v and r['condition_id'] == c} == {
                (p, e) for p in [1, 3, 5] for e in [860101, 860113, 860125]}


@pytest.mark.parametrize('period', [1, 10])
def test_no_current_or_future_occupancy_leak(period):
    busy = np.random.default_rng(31).random((40, 3)) < .5
    original = causal_markov_theta(busy, .2, .2, period)
    for cutoff in [0, 1, 9, 10, 11, 27]:
        altered = busy.copy(); altered[cutoff:] = ~altered[cutoff:]
        changed = causal_markov_theta(altered, .2, .2, period)
        np.testing.assert_array_equal(original['theta'][:cutoff+1], changed['theta'][:cutoff+1])
    assert original['theta_input_cutoff_slot'].shape == busy.shape
    assert np.all(original['theta_input_cutoff_slot'] < np.arange(len(busy))[:, None])


def test_transition_semantics_stationary_prior_and_sample_hold():
    busy = np.zeros((30, 2), bool); busy[9, 0] = True
    x = causal_markov_theta(busy, .1, .3, 10)
    np.testing.assert_allclose(x['theta'][0:10], .75)
    np.testing.assert_allclose(x['theta'][10:20], [[.3, .9]] * 10)
    assert np.all(x['theta_input_cutoff_slot'][19] == 9)
    assert np.all(x['theta_target_slot'][19] == 10)
    np.testing.assert_allclose(x['theta'][20:30], .9)


def test_changing_current_state_does_not_change_current_forecast():
    busy = np.array([[False], [True], [False]], bool)
    x = causal_markov_theta(busy, .2, .2, 1)
    np.testing.assert_allclose(x['theta'].ravel(), [.5, .8, .2])


def test_same_initial_availability_as_original_fifty_slot_history():
    busy = np.ones((70, 2), bool)
    for period in [1, 10]:
        x = causal_markov_theta(busy, .2, .2, period, start_slot=50)
        np.testing.assert_allclose(x['theta'][:50], .5)
        np.testing.assert_array_equal(x['theta_target_slot'][:50], -1)
        np.testing.assert_array_equal(x['theta_input_cutoff_slot'][:50], -1)
        np.testing.assert_allclose(x['theta'][50:], .2)
        assert np.all(x['theta_input_cutoff_slot'][50] == 49)


@pytest.mark.parametrize('period', [0, -1, True, 1.5])
def test_invalid_period_rejected(period):
    with pytest.raises(ValueError):
        causal_markov_theta(np.zeros((4, 1), bool), .2, .2, period)


def test_overlay_owns_changed_arrays_and_preserves_all_other_inputs():
    @dataclass
    class Trace:
        occupancy: np.ndarray
        theta: np.ndarray
        theta_input_cutoff_slot: np.ndarray
        theta_target_slot: np.ndarray
        quality_mbps: np.ndarray
        prediction_model_hash: str
    trace = Trace(np.zeros((4, 2), bool), np.full((4, 2), .123),
                  np.arange(4)-1, np.arange(4), np.ones((4, 2)), 'original')
    arrays = causal_markov_theta(trace.occupancy, .2, .2, 1)
    new = replace_theta(trace, arrays, {'source': 'analytic'})
    assert unchanged_trace_hash(new) == unchanged_trace_hash(trace)
    new.theta[0] = 0
    np.testing.assert_allclose(trace.theta, .123)
    np.testing.assert_allclose(arrays['theta'][0], .5)


def test_multichannel_clock_skill_counts_updates_not_channels():
    from types import SimpleNamespace
    busy = np.zeros((5500, 10), bool)
    for period in [1, 10]:
        arrays = causal_markov_theta(busy, .2, .2, period, start_slot=50)
        trace = SimpleNamespace(**arrays, occupancy=busy, slots=len(busy))
        skill = theta_skill(trace, 500, period)
        assert skill['scheduled_updates_scored'] == 5000 // period
        assert skill['scheduled_updates_total'] == 5450 // period
        assert skill['source_age_mean_slots'] == (1 if period == 1 else 5.5)
        assert skill['brier'] == pytest.approx(.04)
