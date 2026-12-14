"""Known-parameter, causal Markov diagnostic, not a trained neural predictor."""
from dataclasses import replace
import numpy as np

from cvn_rl.simulation.revision_physics_spec import array_hash, digest


def causal_markov_theta(occupancy, p01, p10, update_slots, start_slot=0):
    """One-step idle forecast made at u from state u-1, held until next update.

    p01 is idle->busy and p10 busy->idle. At zero, use stationary idle prior.
    Current occupancy is only used after it becomes a past BS observation.
    """
    busy = np.asarray(occupancy)
    if busy.ndim != 2 or busy.dtype != np.bool_:
        raise ValueError('occupancy must be a boolean slot x channel array')
    if not (0 < p01 < 1 and 0 < p10 < 1):
        raise ValueError('irreducible transition probabilities required')
    if isinstance(update_slots, bool) or not isinstance(update_slots, int) or update_slots < 1:
        raise ValueError('positive integer update period required')
    if isinstance(start_slot, bool) or not isinstance(start_slot, int) or start_slot < 0:
        raise ValueError('nonnegative integer start slot required')
    t = np.arange(len(busy))
    updated = np.where(t >= start_slot, start_slot + (t-start_slot)//update_slots*update_slots, -1)
    cutoff = np.where(updated >= 0, updated - 1, -1)
    theta = np.full(busy.shape, p10 / (p01 + p10), dtype=np.float32)
    known = cutoff >= 0
    theta[known] = np.where(busy[cutoff[known]], p10, 1 - p01)
    return dict(theta=theta,
                theta_input_cutoff_slot=np.broadcast_to(cutoff[:, None], busy.shape).copy(),
                theta_target_slot=np.broadcast_to(updated[:, None], busy.shape).copy())


def replace_theta(trace, arrays, model_identity):
    # Dataclass replacement owns the changed arrays; original loaded trace stays intact.
    return replace(trace, **{k: v.copy() for k, v in arrays.items()},
                   prediction_model_hash=digest(model_identity))


def unchanged_trace_hash(trace):
    """All array fields except the three explicitly changed theta fields."""
    changed = {'theta', 'theta_input_cutoff_slot', 'theta_target_slot'}
    return array_hash({k: v for k, v in vars(trace).items()
                       if isinstance(v, np.ndarray) and k not in changed})


def theta_skill(trace, warmup, update_slots):
    p = trace.theta[warmup:]
    y = ~trace.occupancy[warmup:]
    fresh = np.all(trace.theta_target_slot[warmup:] == np.arange(warmup, trace.slots)[:, None], axis=1)
    return dict(brier=float(np.mean((p - y) ** 2)),
                accuracy=float(np.mean((p > .5) == y)),
                fresh_brier=float(np.mean((p[fresh] - y[fresh]) ** 2)),
                prediction_min=float(p.min()), prediction_max=float(p.max()),
                scheduled_updates_scored=int(fresh.sum()),
                scheduled_updates_total=int(np.unique(
                    trace.theta_target_slot[trace.theta_target_slot >= 0]).size),
                added_theta_broadcasts_per_scored_episode=int(fresh.sum()) - 500,
                source_age_mean_slots=float(np.mean(
                    np.arange(warmup, trace.slots)[:, None] - trace.theta_input_cutoff_slot[warmup:])),
                constant_half_brier=.25)
