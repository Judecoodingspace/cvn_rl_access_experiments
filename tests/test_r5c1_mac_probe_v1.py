import copy
from collections import deque
from types import SimpleNamespace
import numpy as np
import pytest
from cvn_rl.experiments.r5c1_framework_v1.environment import AccessEnvironment
from cvn_rl.experiments.r5c1_framework_v1.schemas import ActionProposal
from cvn_rl.experiments.r5c1_mac_probe_v1.mac import allocate, execute


def fixture():
    arrays = dict(arrivals=np.zeros((1, 10), int), contention_priority=np.tile(np.arange(10)[:, None], (1, 10))[None],
        cap_mw=np.ones((1, 10, 10)), gain_pu_true=np.full((1, 10, 10), .001),
        occupancy=np.zeros((1, 10), bool), gain_bs_true=np.full((1, 10, 10), .01),
        bandwidth_mhz=np.ones((1, 10)), noise_mw=np.full((1, 10), .001),
        pu_to_vt_interference_mw=np.zeros((1, 10, 10)), pu_tolerance_mw=np.full((1, 10), .0001))
    env = AccessEnvironment(SimpleNamespace(arrays=arrays), 'A')
    env.queues[0] = deque([[32000., 0]])
    env.queues[1] = deque([[32000., 0], [32000., 0]])
    env.begin(0, True)
    masks = np.zeros((10, 21), bool); masks[:, 0] = True; masks[:2, [1, 3]] = True
    contexts = [SimpleNamespace(t=0, mask=m) for m in masks]
    proposals = [ActionProposal(0, 1., 1), ActionProposal(0, 1., 1)]+[ActionProposal() for _ in range(8)]
    return env, contexts, proposals, np.full((10, 10), 4000.)


def test_original_matches_all_physical_fields():
    env, ctx, requests, bits = fixture(); reference = copy.deepcopy(env)
    expected = reference.execute(0, requests)
    actual = execute(env, 0, requests, ctx, bits, 'original')
    for k, value in expected.items():
        if isinstance(value, np.ndarray): np.testing.assert_array_equal(actual[k], value)
        else: assert actual[k] == value
    np.testing.assert_array_equal(env.load, reference.load)


def test_reassign_preserves_requests_and_executes_actual_channel():
    env, ctx, requests, bits = fixture()
    # Higher queue gives VT1 the initial grant, even though VT0 has priority.
    env.bundle.arrays['occupancy'][0, 1] = True
    event = execute(env, 0, requests, ctx, bits, 'queue_service_reassign')
    assert event['initial_grants'][1] and event['reassigned'][0]
    assert event['channels'][0] == 1 and event['channels'][1] == 0
    assert event['served_bits'][0] == 0 and event['access_violation'][0]
    assert event['pu_violation'][1] and event['interference_mw'][1] == .001
    assert event['served_bits'][1] > 0
    assert event['attempted'].sum() == 2 and event['transmitted'].sum() == 2
    assert event['contention_lost'].sum() == 0
    np.testing.assert_array_equal(event['requested_channels'][:2], [0, 0])
    np.testing.assert_array_equal(env.load[:2], [.2, 0.])
    assert event['reward'][0] < -2


def test_no_mask_expansion_or_idle_activation():
    env, ctx, requests, bits = fixture()
    for c in ctx[:2]: c.mask[3] = False
    event = execute(env, 0, requests, ctx, bits, 'queue_service_reassign')
    assert event['transmitted'].sum() == 1 and event['reassigned'].sum() == 0
    assert event['contention_lost'][0]
    assert not event['transmitted'][2:].any()


def test_allocator_deterministic_uses_only_declared_reports():
    env, ctx, requests, bits = fixture()
    args = (requests, np.stack([c.mask for c in ctx]), np.array([1, 2]+[0]*8),
            np.array([32000., 64000.]+[0.]*8), bits, env.bundle.arrays['contention_priority'][0])
    first = allocate(*args, 'queue_service_reassign')
    # Changing truth has no effect because the allocator has no truth input.
    env.bundle.arrays['occupancy'][:] = True
    env.bundle.arrays['gain_pu_true'][:] = 100.
    second = allocate(*args, 'queue_service_reassign')
    for k in first: np.testing.assert_array_equal(first[k], second[k])
    bad = list(requests); bad[0] = ActionProposal(2, 1., 5)
    with pytest.raises(ValueError, match='masked'):
        allocate(bad, *args[1:], 'queue_service_reassign')
