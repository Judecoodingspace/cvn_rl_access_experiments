"""Measured-input-only masks and deterministic power for the candidate revision."""
import numpy as np


def robust_cap(original_cap_mw, calibration_multiplier):
    cap = np.asarray(original_cap_mw, dtype=float)
    if not np.all(np.isfinite(cap)) or np.any((cap < 0) | (cap > 1)):
        raise ValueError('original cap must be finite and in [0,1] mW')
    if not np.isfinite(calibration_multiplier) or calibration_multiplier < 1:
        raise ValueError('training-derived multiplier must be >=1')
    return cap / calibration_multiplier


def busy_posterior(idle_prior, sensed_idle, pd=.9, pfa=.1):
    idle = np.asarray(idle_prior, dtype=float)
    if not np.all(np.isfinite(idle)) or np.any((idle < 0) | (idle > 1)):
        raise ValueError('neural idle prior must lie in [0,1]')
    if not (0 < pd < 1 and 0 < pfa < 1):
        raise ValueError('sensing parameters must lie strictly inside (0,1)')
    seen_idle = np.asarray(sensed_idle, dtype=bool)
    busy = 1-idle
    busy_likelihood = np.where(seen_idle, 1-pd, pd)
    idle_likelihood = np.where(seen_idle, 1-pfa, pfa)
    return busy*busy_likelihood / np.maximum(busy*busy_likelihood+idle*idle_likelihood, 1e-15)


def physical_mask(panel, sensed_idle, cap_mw, free, has_queue):
    local = np.zeros(11, dtype=bool); local[0] = True
    if panel not in ['A', 'B']:
        raise ValueError('unknown panel')
    if has_queue:
        local[1:] = np.asarray(sensed_idle, bool) if panel == 'A' else (np.asarray(cap_mw) > 0) & np.asarray(free, bool)
    return local


def proposed_mask(panel, common_mask, neural_idle_prior, sensed_idle, threshold=.15):
    result = np.array(common_mask, dtype=bool, copy=True)
    if not 0 <= threshold <= 1:
        raise ValueError('risk threshold must lie in [0,1]')
    if panel == 'A':
        result[1:] &= busy_posterior(neural_idle_prior, sensed_idle) <= threshold
    elif panel != 'B':
        raise ValueError('unknown panel')
    result[0] = True
    return result


def deterministic_ul_power(cap_mw, neural_idle_prior, busy_backoff=.25):
    cap = np.asarray(cap_mw, dtype=float)
    idle = np.asarray(neural_idle_prior, dtype=float)
    if not 0 <= busy_backoff <= 1 or not np.all(np.isfinite(idle)) or np.any((idle < 0) | (idle > 1)):
        raise ValueError('invalid probability or backoff')
    if not np.all(np.isfinite(cap)) or np.any((cap < 0) | (cap > 1)):
        raise ValueError('invalid calibrated cap')
    return cap*(busy_backoff+(1-busy_backoff)*idle)


def nominal_mask(local_mask, panel):
    out = np.zeros(21, dtype=bool); out[0] = True
    out[(1 if panel == 'A' else 2)::2] = np.asarray(local_mask, bool)[1:]
    return out
