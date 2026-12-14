import numpy as np
from ..r5c1_framework_v4.engine import build as v4_build,evaluate as v4_evaluate,state_hash
from ..r5c1_framework_v2_candidate.protection import deterministic_ul_power
from .protocol import specification


def build(row,root):
    if row!='B2':raise ValueError('UL B2 only')
    return v4_build(row,root,specification())


def evaluate(parent,seed,score_slots=2500):
    before=state_hash(parent);r=v4_evaluate(parent,seed,score_slots)
    assert state_hash(parent)==before
    return r


def check_power(engine):
    for ctx,p in zip(engine.last_contexts,engine.last_proposals):
        if ctx is None:continue
        # Preserve v4's raw common-cap observation. Its service-ranking helper
        # scales a private copy; actual requested power is scaled exactly once.
        np.testing.assert_allclose(ctx.observation[57:67],ctx.cap_mw,rtol=1e-6,atol=1e-9)
        expected=0. if p.channel<0 else .75*float(deterministic_ul_power(ctx.cap_mw[p.channel],ctx.observation[10+p.channel],.25))
        assert np.isclose(p.power_mw,expected,rtol=1e-6,atol=1e-9)
        if p.channel>=0:assert p.power_mw<=ctx.cap_mw[p.channel]+1e-9
