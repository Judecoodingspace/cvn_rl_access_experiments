import copy
import numpy as np
from test_r5c1_mac_probe_v1 import fixture
from cvn_rl.experiments.r5c1_mac_guard_probe_v1.mac import execute, scheduler_contexts
from cvn_rl.experiments.r5c1_mac_probe_v1.mac import allocate
from cvn_rl.experiments.vt_pu_contention_pilot_v1.environment import arbitrate


def setup():
    env, ctx, requests, bits = fixture()
    for c in ctx:
        c.observation = np.zeros(77); c.observation[10:20] = .6
        c.sensed_busy = np.zeros(10, bool)
    return env, ctx, requests, bits


def test_queue_only_exactly_matches_existing_queue_arbitration():
    env, ctx, requests, bits = setup()
    original = np.stack([c.mask for c in ctx]); actions = np.array([p.action for p in requests])
    expected = arbitrate(actions, original, np.array([1, 2]+[0]*8), np.array([32000., 64000.]+[0.]*8),
        np.stack([bits, np.zeros_like(bits)], -1), env.bundle.arrays['contention_priority'][0], 'B_queue_service')
    event = execute(env, 0, requests, ctx, bits, 'queue_only')
    np.testing.assert_array_equal(event['transmitted'], expected['grants'])
    assert event['initial_grants'][1] and event['contention_lost'][0]
    assert not event['reassigned'].any()


def test_threshold_restricts_fallback_only_not_initial_winners():
    env, ctx, requests, bits = setup()
    strict = copy.deepcopy(env)
    liberal_event = execute(env, 0, requests, ctx, bits, 'reassign_p10')
    strict_event = execute(strict, 0, requests, ctx, bits, 'reassign_p05')
    np.testing.assert_array_equal(liberal_event['initial_grants'], strict_event['initial_grants'])
    assert liberal_event['reassigned'][0] and not strict_event['reassigned'].any()
    assert .05 < liberal_event['pu_busy_posterior'][0, 1] < .10
    # Initial grant is permitted despite failing the stricter fallback limit.
    assert strict_event['transmitted'][1]
    np.testing.assert_array_equal(liberal_event['requested_actions'], strict_event['requested_actions'])


def test_posterior_uses_local_sensing_and_keeps_policy_masks_untouched():
    env, ctx, requests, bits = setup()
    original = np.stack([c.mask.copy() for c in ctx])
    ctx[0].sensed_busy[1] = True
    event = execute(env, 0, requests, ctx, bits, 'reassign_p10')
    assert not event['reassigned'][0]
    np.testing.assert_array_equal(original, np.stack([c.mask for c in ctx]))
    assert not event['transmitted'][2:].any()


def test_initial_winners_are_unchanged_for_all_three_filters():
    env, ctx, requests, bits = setup()
    original = np.stack([c.mask for c in ctx]); q = np.array([1, 2]+[0]*8); pending = q*32000.
    expected = allocate(requests, original, q, pending, bits, env.bundle.arrays['contention_priority'][0], 'queue_service_reassign')
    for variant in ['queue_only', 'reassign_p10', 'reassign_p05']:
        adapted, risk, edges, _ = scheduler_contexts(ctx, requests, variant)
        plan = allocate(requests, np.stack([c.mask for c in adapted]), q, pending, bits,
                        env.bundle.arrays['contention_priority'][0], 'queue_service_reassign')
        np.testing.assert_array_equal(expected['initial_grants'], plan['initial_grants'])
        assert np.all(~edges | original[:, 1::2])
