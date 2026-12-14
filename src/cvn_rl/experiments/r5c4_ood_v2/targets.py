"""Unchanged supervised target, with explicit future-window indices."""
from types import SimpleNamespace
import numpy as np
from cvn_rl.experiments.r5c2_v2.data import target_values

UPDATES = np.arange(200,5200,10)
DECISIONS = np.arange(200,5200)


def build(rates, reference):
    if rates.shape != (5300,15,10) or not np.isfinite(rates).all():
        raise ValueError('invalid local rate array')
    bundle = SimpleNamespace(arrays=dict(rate_mbps=rates,report_mask=np.ones_like(rates,dtype=bool)))
    z = target_values(bundle,DECISIONS-1,dict(delay_ms=5,qv=.1,qt=.1,horizon_ms=100)).astype(np.float32)
    y = np.clip(z/reference,0,1).astype(np.float32)
    return dict(z=z,y=y)
