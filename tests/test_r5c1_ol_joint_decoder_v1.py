import itertools
import numpy as np
from cvn_rl.experiments.r5c1_ol_joint_decoder_v1.engine import decode


def test_global_alternative_beats_duplicate_independent_argmax():
    values=np.array([[0,10,9],[0,8,0.]])
    np.testing.assert_array_equal(decode(values,np.ones_like(values,bool)),[2,1])


def test_mask_and_idle_retained_when_no_useful_legal_assignment():
    values=np.array([[0,100,-2],[0,5,4.]])
    masks=np.array([[1,0,1],[1,0,0]],bool)
    np.testing.assert_array_equal(decode(values,masks),[0,0])


def test_small_assignment_matches_exhaustive_local_score_objective():
    rng=np.random.default_rng(72)
    for _ in range(20):
        values=rng.normal(size=(3,4));masks=rng.random((3,4))>.3;masks[:,0]=True
        actions=decode(values,masks)
        feasible=[a for a in itertools.product(range(4),repeat=3) if all(masks[v,x] for v,x in enumerate(a))
            and len([x for x in a if x])==len(set(x for x in a if x))]
        best=max(sum(values[v,a[v]] for v in range(3)) for a in feasible)
        assert np.isclose(sum(values[v,actions[v]] for v in range(3)),best)
