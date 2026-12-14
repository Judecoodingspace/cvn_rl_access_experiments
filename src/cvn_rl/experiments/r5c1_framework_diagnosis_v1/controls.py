"""Candidate masks using only the already authorized proposed observation.

These controls never consume current channel truth or other users' selections.
The original physical safety mask and common cap remain upper bounds.
"""
import hashlib
from dataclasses import replace
import numpy as np
from ..r5c1_framework_v1.schemas import frozen
from ..r5c1_framework_v2_candidate.protection import nominal_mask


def private_uniform(vehicle, channel):
    payload = f'r5c1-private-shortlist-v1:{vehicle}:{channel}'.encode('ascii')
    integer = int.from_bytes(hashlib.sha256(payload).digest()[:8], 'big')
    return (integer + .5) / 2**64


def service_proxy(observation, reference, bandwidth, panel, eta=.25):
    """Past noise-only CQI converted to the power actually requested.

    Multiplication by the predicted idle probability discounts busy periods;
    this is a ranking proxy, not an unbiased rate or a PU risk estimator.
    """
    o = np.asarray(observation)
    bandwidth = np.asarray(bandwidth, float)
    past_rate = np.clip(o[20:30], 0, 1) * reference
    power = np.ones(10) if panel == 'A' else o[57:67] * (eta + (1-eta)*o[10:20])
    snr_ref = np.expm1(np.log(2)*past_rate/bandwidth)
    return np.clip(o[10:20], 0, 1) * bandwidth * np.log1p(power*snr_ref)/np.log(2)


def candidate_mask(ctx, panel, reference, bandwidth, ol_keep=2, ul_relative=.5, eta=.25):
    local = np.array(ctx.local_mask, bool, copy=True)
    legal = np.flatnonzero(local[1:])
    score = service_proxy(ctx.observation, reference, bandwidth, panel, eta)
    if legal.size and panel == 'A':
        # Fixed per-user preferences avoid all VTs following the same ranking.
        # At least two channels (when available) and no-access remain for RL.
        weight = np.sqrt(np.maximum(score, .1))
        keys = np.array([-np.log(private_uniform(ctx.vehicle, int(m)))/weight[m] for m in legal])
        keep = legal[np.argsort(keys, kind='stable')[:ol_keep]]
        local[1:] = False
        local[1+keep] = True
    elif legal.size and panel == 'B':
        # The free-set has already been applied at this user's actual turn.
        local[1:] &= score >= ul_relative * score[legal].max()
    local[0] = True
    if np.any(local & ~ctx.local_mask):
        raise AssertionError('candidate expanded the original safety mask')
    return replace(ctx, local_mask=frozen(local), mask=frozen(nominal_mask(local, panel)))
