import numpy as np
from cvn_rl.experiments.r5c1_framework_v1.schemas import DecisionContext
from cvn_rl.experiments.r5c1_framework_diagnosis_v1.controls import candidate_mask
from cvn_rl.experiments.r5c1_ol_load_aware_v1.engine import shortlist


def context(vehicle=0):
    obs=np.zeros(77,np.float32);obs[10:20]=.9;obs[20:30]=.7
    return DecisionContext(vehicle,12,12,12,obs,np.ones(21,bool),np.ones(11,bool),np.zeros(10,bool),True,np.ones(10))


def test_zero_load_exactly_recovers_existing_private_shortlist():
    for v in range(10):
        c=context(v);a=shortlist(c,20,np.ones(10),np.zeros(10));b=candidate_mask(c,'A',20,np.ones(10))
        np.testing.assert_array_equal(a.mask,b.mask)


def test_congested_candidate_is_demoted_without_expanding_safety():
    c=context();a=shortlist(c,20,np.ones(10),np.zeros(10));p=np.zeros(10)
    candidates=np.flatnonzero(a.local_mask[1:]);p[candidates]=100
    b=shortlist(c,20,np.ones(10),p)
    assert not b.local_mask[1+candidates].any() and b.local_mask.sum()==3 and b.local_mask[0]
    safe=c.local_mask.copy();safe[1+np.flatnonzero(b.local_mask[1:])]=False
    c=DecisionContext(c.vehicle,c.t,c.active_index,c.global_controlled,c.observation,c.mask,safe,c.sensed_busy,c.has_queue,c.cap_mw)
    b=shortlist(c,20,np.ones(10),p)
    assert not np.any(b.local_mask & ~safe)


def test_empty_and_single_channel_masks_keep_idle_and_legal_actions():
    for n in [0,1]:
        c=context();safe=np.zeros(11,bool);safe[0]=True;safe[1:1+n]=True
        c=DecisionContext(c.vehicle,c.t,c.active_index,c.global_controlled,c.observation,c.mask,safe,c.sensed_busy,c.has_queue,c.cap_mw)
        a=shortlist(c,20,np.ones(10),np.arange(10))
        np.testing.assert_array_equal(a.local_mask,safe)
