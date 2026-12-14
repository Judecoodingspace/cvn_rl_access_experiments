"""Implement exactly the development candidate, without new measurements."""
from dataclasses import replace
import numpy as np
from ..r5c1_framework_diagnosis_v1.controls import candidate_mask, service_proxy
from ..r5c1_framework_v1.schemas import frozen
from ..r5c1_framework_v2_candidate.protection import nominal_mask


def adapt_context(ctx, panel, reference, bandwidth, controls):
    if panel == 'A':
        return candidate_mask(ctx, panel, reference, bandwidth, ol_keep=controls['OL_keep'])
    if panel != 'B': raise ValueError('unknown panel')
    observation = ctx.observation.copy()
    observation[57:67] *= controls['UL_power_factor']
    score = service_proxy(observation, reference, bandwidth, 'B', controls['UL_eta'])
    local = ctx.local_mask.copy(); legal = local[1:]
    if legal.any(): local[1:] &= score >= controls['UL_relative_floor']*score[legal].max()
    if np.any(local & ~ctx.local_mask) or not local[0]: raise AssertionError('mask expanded physical permissions')
    return replace(ctx, local_mask=frozen(local), mask=frozen(nominal_mask(local,'B')))
