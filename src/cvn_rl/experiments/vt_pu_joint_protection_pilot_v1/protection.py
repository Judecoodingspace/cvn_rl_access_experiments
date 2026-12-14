"""Decision rules with explicit causal inputs, separate from calibration truth."""
import numpy as np

from cvn_rl.simulation.revision_physics import PhysicalBundle
from cvn_rl.simulation.revision_physics_spec import digest

VARIANTS = ['C0_baseline', 'C1_ol_review', 'C2_ul_calibrated', 'C3_combined']


def effective_report_age(arrays, slots):
    source = arrays['cam_source_slot'][arrays['cap_source_slot'][:slots]]
    age = np.arange(slots) - source
    if np.any(age < 0):
        raise ValueError('report source is in the future')
    return age.astype(float)  # Original protocol: 1 ms slots.


def age_margins(age_ms, calibration):
    bins = np.searchsorted(calibration['age_bin_edges_ms'], age_ms, side='right')
    values = np.asarray(calibration['age_margins'])
    if np.any(~np.isfinite(values)) or np.any(values < 4):
        raise ValueError('calibrated margin must be finite and at least baseline 4')
    return values[bins]


def calibrated_bundle(bundle, calibration):
    a = bundle.arrays
    margins = age_margins(effective_report_age(a, bundle.slots), calibration)
    maximum = calibration['p_max_mw']
    cap = np.minimum(maximum, a['pu_tolerance_mw'][:, None, :] /
                     (margins[:, None, None] * a['gain_pu_estimated']))
    if np.any(cap > a['cap_mw'] + 1e-12):
        raise AssertionError('calibration unexpectedly relaxed baseline cap')
    arrays = {**a, 'cap_mw': cap, 'power_cap': cap / maximum}
    identity = digest(dict(parent_spec_hash=bundle.spec_hash,
                           age_protection_calibration=calibration['parameter_hash']))
    return PhysicalBundle(arrays, bundle.slots, bundle.future_slots, bundle.seed, bundle.split, identity), margins


def busy_posterior(theta, idle_reports, busy_reports, pd, pfa):
    """Conditional-independence engineering model, not a deployment guarantee."""
    if not 0 < pd < 1 or not 0 < pfa < 1:
        raise ValueError('nondegenerate calibrated sensing probabilities required')
    theta = np.clip(np.asarray(theta, float), 1e-12, 1-1e-12)
    log_odds = np.log1p(-theta) - np.log(theta)
    log_odds = log_odds + idle_reports*np.log((1-pd)/(1-pfa)) + busy_reports*np.log(pd/pfa)
    return 1 / (1 + np.exp(-np.clip(log_odds, -700, 700)))


def review_masks(masks, backlog, theta, calibration):
    """Only original masks, queue-report availability and causal theta are read.

    Under fixed zero switching timers, both enabled modes and theta>.5, the
    original OL mask of a nonempty queue is exactly its local sensing decision.
    No inference is made from a queue-empty mask or theta-blocked channel.
    """
    masks = np.asarray(masks, bool)
    eligible = np.asarray(theta) > .5
    valid = np.asarray(backlog, bool)[:, None] & eligible[None, :]
    local_idle = masks[:, 1::2]
    idle = (valid & local_idle).sum(axis=0)
    busy = (valid & ~local_idle).sum(axis=0)
    posterior = busy_posterior(theta, idle, busy, calibration['sensing_pd'], calibration['sensing_pfa'])
    accepted = eligible & ((idle+busy)>0) & (posterior <= calibration['ol_busy_posterior_max'])
    filtered = masks.copy(); filtered[:, 1::2] &= accepted[None, :]
    return filtered, dict(posterior=posterior, idle_reports=idle, busy_reports=busy,
                          valid_reports=idle+busy, accepted_channels=accepted,
                          raw_backlogged_ol_candidates=int(local_idle.sum()),
                          reviewed_backlogged_ol_candidates=int(filtered[:,1::2].sum()))
