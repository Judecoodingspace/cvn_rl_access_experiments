"""Causal allocation adapter, reusing the existing FIFO and PHY execution.

Only requesters can be reassigned, inside their original decision masks.
The new scheduler additionally receives current queue reports and causal
service estimates. It never receives occupancy/gain truth. Native policy
requests remain the actions credited with the resulting reward.
"""
import time
import numpy as np
from ..vt_pu_contention_pilot_v1.environment import arbitrate
from ..r5c1_framework_v1.environment import AccessEnvironment
from ..r5c1_framework_v1.schemas import ActionProposal


VARIANTS = ('original', 'queue_service_reassign')


def allocate(proposals, masks, queue_counts, pending_bits, estimated_ol_bits, priority, variant):
    if variant not in VARIANTS:
        raise ValueError('unknown MAC variant')
    masks = np.asarray(masks, bool)
    actions = np.array([p.action for p in proposals], int)
    if masks.shape != (10, 21) or len(proposals) != 10:
        raise ValueError('expected ten OL users and 21 nominal actions')
    for v, p in enumerate(proposals):
        expected = 0 if p.channel < 0 else 1+2*p.channel
        if p.action != expected or not masks[v, p.action]:
            raise ValueError('invalid or masked OL request')
        if p.power_mw != (0. if p.channel < 0 else 1.):
            raise ValueError('OL must use no-access or Pmax')
    estimated = np.stack([estimated_ol_bits, np.zeros_like(estimated_ol_bits)], axis=-1)
    return arbitrate(actions, masks, np.asarray(queue_counts), np.asarray(pending_bits),
                     estimated, np.asarray(priority),
                     'A_random' if variant == 'original' else 'C_reassign')


def execute(env, t, proposals, contexts, estimated_ol_bits, variant):
    """Execute one allocation without duplicating/modifying physical equations."""
    started = time.perf_counter()
    if env.panel != 'A':
        raise ValueError('this adapter only implements OL')
    masks = np.zeros((10, 21), bool); masks[:, 0] = True
    for v, ctx in enumerate(contexts):
        if ctx is not None:
            if ctx.t != t:
                raise ValueError('stale scheduler context')
            masks[v] = ctx.mask
    counts = np.array([len(q) for q in env.queues])
    pending = np.array([sum(p[0] for p in q) for q in env.queues])
    plan = allocate(proposals, masks, counts, pending, estimated_ol_bits,
                    env.bundle.arrays['contention_priority'][t], variant)
    allocation_seconds = time.perf_counter()-started
    requested_channels = np.array([p.channel for p in proposals])
    if variant == 'original':
        event = AccessEnvironment.execute(env, t, proposals)
    else:
        final = [ActionProposal(int(plan['channels'][v]), 1., int(plan['final_actions'][v]))
                 if plan['grants'][v] else ActionProposal() for v in range(10)]
        # One final grant per channel: the original physical executor handles
        # its actual power, service, interference, queues and PU violations.
        event = AccessEnvironment.execute(env, t, final)
        event['attempted'] = plan['active'].copy()
        event['contention_lost'] = plan['active'] & ~plan['grants']
        event['proposal_mw'] = np.array([p.power_mw for p in proposals])
        event['positive_proposals'] = event['proposal_mw'] > 0
        # Current channel is the original failed request for losers and actual
        # granted channel for winners, matching the original request semantics.
        for v in np.flatnonzero(plan['active']):
            env.current_channel[v] = plan['channels'][v]
            event['channels'][v] = plan['channels'][v]
        env.load = plan['contenders']/10
        event['reward'] = np.clip(event['served_bits']/32000-event['dropped']
            -.25*event['contention_lost']-2*event['access_violation']
            -.05*event['queue_packets']/10, -3, 2)
    if not np.array_equal(event['transmitted'], plan['grants']):
        raise AssertionError('allocation and physical transmissions disagree')
    tx = np.flatnonzero(event['transmitted'])
    if len(set(event['channels'][tx])) != len(tx):
        raise AssertionError('duplicate final channel')
    for v in tx:
        if not masks[v, 1+2*event['channels'][v]]:
            raise AssertionError('reassigned outside original policy mask')
    idle_usable = sum(any(masks[v, 1+2*c] for v in np.flatnonzero(plan['active'] & ~plan['grants']))
                      for c in range(10) if c not in set(event['channels'][tx]))
    event.update(requested_channels=requested_channels, requested_actions=np.array([p.action for p in proposals]),
        initial_grants=plan['initial_grants'].copy(), reassigned=plan['grants'] & ~plan['initial_grants'],
        original_contenders=plan['contenders'].copy(), scheduler_masks=masks,
        proxy_bits=np.asarray(estimated_ol_bits).copy(), pre_queue=counts, pre_pending_bits=pending,
        empty_usable_channels=int(idle_usable), allocator_seconds=allocation_seconds)
    env.last_control_seconds += allocation_seconds
    return event
