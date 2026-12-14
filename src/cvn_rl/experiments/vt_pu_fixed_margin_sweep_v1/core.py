"""Fixed base margin, constant within each episode; no online truth or age."""
import numpy as np
from cvn_rl.experiments.vt_pu_fixed_margin_joint_v1.core import FIXED_KAPPA, CAP_KEYS, fixed_bundle
from cvn_rl.simulation.revision_physics import PhysicalBundle
from cvn_rl.simulation.revision_physics_spec import digest
from cvn_rl.experiments.vt_pu_current_figures_v1.core import summarize


def fixed_scaled_bundle(bundle, factor, p_max_mw=1.):
    if isinstance(factor, bool) or factor not in [1,2,4]:
        raise ValueError('Only lambda=1/2/4 is authorized')
    if factor == 1:
        return fixed_bundle(bundle, FIXED_KAPPA, p_max_mw)
    if p_max_mw != 1.:
        raise ValueError('Original Pmax required')
    a = bundle.arrays
    estimate = a['gain_pu_estimated']
    if np.any(~np.isfinite(estimate)) or np.any(estimate <= 0):
        raise ValueError('Positive finite estimated gains required')
    kappa = FIXED_KAPPA * factor
    cap = np.minimum(p_max_mw, a['pu_tolerance_mw'][:,None,:] / (kappa * estimate))
    arrays = {**a, 'cap_mw': cap, 'power_cap': cap / p_max_mw}
    identity = digest(dict(parent_spec_hash=bundle.spec_hash, fixed_base_kappa=FIXED_KAPPA,
                           extra_multiplier=factor, effective_constant_kappa=kappa))
    result = PhysicalBundle(arrays, bundle.slots, bundle.future_slots, bundle.seed, bundle.split, identity)
    return result, np.full(bundle.slots, kappa)


def pooled_contrast(fn, fd, an, ad, draws):
    """Paired difference of pooled ratios, never a mean of episode ratios."""
    fm = float(fn.sum()/fd.sum()) if fd.sum() else None
    am = float(an.sum()/ad.sum()) if ad.sum() else None
    fden, aden = fd[draws].sum(axis=(1,2)), ad[draws].sum(axis=(1,2))
    valid = (fden > 0) & (aden > 0)
    boot = fn[draws].sum(axis=(1,2))[valid]/fden[valid] - an[draws].sum(axis=(1,2))[valid]/aden[valid]
    low, high = [float(v) for v in np.quantile(boot,[.025,.975])] if len(boot) else [None,None]
    return dict(fixed_mean=fm, age_mean=am, mean=fm-am if fm is not None and am is not None else None,
                low=low, high=high)


def paired_macro(fixed, age, draws):
    return dict(fixed_mean=float(fixed.mean()), age_mean=float(age.mean()),
                **summarize(fixed-age,draws))
