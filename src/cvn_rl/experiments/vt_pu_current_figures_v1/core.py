import numpy as np
from cvn_rl.simulation.revision_physics import PhysicalBundle
from cvn_rl.simulation.revision_physics_spec import digest
from cvn_rl.experiments.vt_pu_joint_protection_pilot_v1.protection import calibrated_bundle


def protected_bundle(bundle,parameters,factor):
    if factor not in [1,2,4]:raise ValueError('only predeclared nonrelaxing multipliers')
    calibrated,margins=calibrated_bundle(bundle,parameters)
    if factor==1:return calibrated,margins
    a=bundle.arrays;margins=margins*factor
    cap=np.minimum(parameters['p_max_mw'],a['pu_tolerance_mw'][:,None,:]/
        (margins[:,None,None]*a['gain_pu_estimated']))
    if np.any(cap>calibrated.arrays['cap_mw']+1e-12):raise AssertionError('cap relaxed')
    arrays={**calibrated.arrays,'cap_mw':cap,'power_cap':cap/parameters['p_max_mw']}
    return PhysicalBundle(arrays,bundle.slots,bundle.future_slots,bundle.seed,bundle.split,
        digest(dict(parent=calibrated.spec_hash,extra_margin_factor=factor))),margins


def summarize(values,draws,numerator=None,denominator=None):
    """Training-seed bootstrap on a fixed trace pool; never impute no exposure."""
    values=np.asarray(values,float)
    if numerator is None:
        if not np.isfinite(values).all():return dict(mean=None,low=None,high=None)
        rows=values.mean(axis=1);mean=float(rows.mean());boot=rows[draws].mean(axis=1)
    else:
        num=np.asarray(numerator,float).sum(axis=1);den=np.asarray(denominator,float).sum(axis=1)
        if den.sum()==0:return dict(mean=None,low=None,high=None)
        mean=float(num.sum()/den.sum());bn=num[draws].sum(axis=1);bd=den[draws].sum(axis=1)
        boot=bn[bd>0]/bd[bd>0]
        if len(boot)==0:return dict(mean=mean,low=None,high=None)
    lo,hi=np.quantile(boot,[.025,.975])
    return dict(mean=mean,low=float(lo),high=float(hi))
