from dataclasses import replace
import numpy as np
from cvn_rl.experiments.r5c1_framework_v1.schemas import DecisionContext
from cvn_rl.experiments.r5c1_framework_v2_candidate.protection import nominal_mask
from cvn_rl.experiments.r5c1_framework_diagnosis_v1.controls import candidate_mask, service_proxy


def ctx(panel='A', vehicle=0):
    o = np.zeros(77 if panel == 'A' else 88, np.float32)
    o[10:20] = .8; o[20:30] = .5; o[57:67] = .05
    local = np.ones(11, bool); local[3] = False
    return DecisionContext(vehicle, 100, 10, 30000, o, nominal_mask(local, panel), local,
                           np.zeros(10, bool), True, o[57:67].copy())


def test_safety_subset_noaccess_and_identity_diversity():
    chosen = []
    for v in range(10):
        c = ctx(vehicle=v); r = candidate_mask(c, 'A', 100., [10]*10)
        assert r.local_mask[0] and r.local_mask.sum() == 3
        assert not np.any(r.local_mask & ~c.local_mask)
        assert np.array_equal(r.mask, nominal_mask(r.local_mask, 'A'))
        chosen.append(tuple(np.flatnonzero(r.local_mask[1:])))
    assert len(set(chosen)) > 1


def test_UL_ignores_sensing_and_disallowed_channels_do_not_set_floor():
    c = ctx('B'); o = c.observation.copy(); o[57:67] = 1e-6; o[57] = .1
    c = replace(c, observation=o)
    r = candidate_mask(c, 'B', 100., [10]*10)
    assert r.local_mask[1] and r.local_mask.sum() == 2
    other = candidate_mask(replace(c, sensed_busy=~c.sensed_busy), 'B', 100., [10]*10)
    assert np.array_equal(r.mask, other.mask)
    l = c.local_mask.copy(); l[1] = False
    r2 = candidate_mask(replace(c, local_mask=l), 'B', 100., [10]*10)
    assert r2.local_mask[1:].sum() == l[1:].sum()


def test_service_power_conversion_and_empty_queue():
    c = ctx('B'); o = c.observation.copy(); o[57:67] = 1; o[10:20] = 1
    assert np.allclose(service_proxy(o, 100., [10]*10, 'B'), 50.)
    o[57:67] = 0
    assert np.array_equal(service_proxy(o, 100., [10]*10, 'B'), np.zeros(10))
    local = np.zeros(11, bool); local[0] = True
    for panel in ['A', 'B']:
        r = candidate_mask(replace(ctx(panel), local_mask=local, has_queue=False), panel, 100., [10]*10)
        assert r.local_mask.sum() == 1 and r.mask.sum() == 1
