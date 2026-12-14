"""Keep initial requests/winners; restrict only free-channel fallback edges."""
from types import SimpleNamespace
import numpy as np
from ..r5c1_framework_v2_candidate.protection import busy_posterior
from ..r5c1_framework_v1.schemas import frozen
from ..r5c1_mac_probe_v1.mac import execute as execute_package

THRESHOLDS = {'queue_only': None, 'reassign_p10': .10, 'reassign_p05': .05}


def scheduler_contexts(contexts, proposals, variant):
    if variant not in THRESHOLDS:
        raise ValueError('unregistered screening variant')
    posterior = np.zeros((10, 10)); edges = np.zeros((10, 10), bool)
    original = np.zeros((10, 21), bool); original[:, 0] = True
    result = [None]*10
    for v, ctx in enumerate(contexts):
        if ctx is None:
            if proposals[v].action != 0: raise ValueError('request without context')
            continue
        original[v] = ctx.mask
        p = proposals[v]
        if not ctx.mask[p.action]: raise ValueError('masked original request')
        posterior[v] = busy_posterior(ctx.observation[10:20], ~ctx.sensed_busy)
        if variant != 'queue_only':
            edges[v] = ctx.mask[1::2] & (posterior[v] <= THRESHOLDS[variant])
        mask = np.zeros(21, bool); mask[0] = ctx.mask[0]; mask[1::2] = edges[v]
        # All requested channels have an initial winner and are occupied before
        # reassignment. Retaining these bits preserves request validity without
        # allowing a high-risk original request to become a free fallback edge.
        mask[p.action] = ctx.mask[p.action]
        if np.any(mask & ~ctx.mask): raise AssertionError('mask expansion')
        result[v] = SimpleNamespace(t=ctx.t, mask=frozen(mask))
    return result, posterior, edges, original


def execute(env, t, proposals, contexts, estimated_ol_bits, variant):
    adapted, posterior, edges, original = scheduler_contexts(contexts, proposals, variant)
    event = execute_package(env, t, proposals, adapted, estimated_ol_bits, 'queue_service_reassign')
    rows = np.flatnonzero(event['reassigned']); cols = event['channels'][rows]
    if variant == 'queue_only':
        if len(rows): raise AssertionError('queue-only granted a fallback')
    elif len(rows):
        if not np.all(edges[rows, cols]): raise AssertionError('fallback did not pass posterior guard')
        if not np.all(posterior[rows, cols] <= THRESHOLDS[variant]): raise AssertionError('posterior threshold exceeded')
    if not np.all(original[np.flatnonzero(event['transmitted']), 1+2*event['channels'][event['transmitted']]]):
        raise AssertionError('final execution left original policy mask')
    event.update(pu_busy_posterior=posterior, reassignment_eligible=edges,
                 original_policy_masks=original)
    return event
