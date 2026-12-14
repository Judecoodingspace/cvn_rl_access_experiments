"""Pure cap replacement. No realized gain or report-age input is consumed."""
import numpy as np
from cvn_rl.simulation.revision_physics import PhysicalBundle
from cvn_rl.simulation.revision_physics_spec import digest

FIXED_KAPPA = 11.859232487307075
CAP_KEYS = {'cap_mw', 'power_cap'}


def fixed_bundle(bundle, kappa, p_max_mw):
    if not np.isfinite(kappa) or kappa != FIXED_KAPPA or p_max_mw != 1.:
        raise ValueError('Only the authorized fixed reference margin and original Pmax are allowed')
    a = bundle.arrays
    estimate = a['gain_pu_estimated']
    if np.any(~np.isfinite(estimate)) or np.any(estimate <= 0):
        raise ValueError('Estimated gains must be finite and positive')
    cap = np.minimum(p_max_mw, a['pu_tolerance_mw'][:, None, :] / (kappa * estimate))
    arrays = {**a, 'cap_mw': cap, 'power_cap': cap / p_max_mw}
    identity = digest(dict(parent_spec_hash=bundle.spec_hash, fixed_kappa=kappa,
                           intervention='fixed reference kappa in warmup and scoring'))
    result = PhysicalBundle(arrays, bundle.slots, bundle.future_slots, bundle.seed, bundle.split, identity)
    return result, np.full(bundle.slots, kappa, dtype=float)
