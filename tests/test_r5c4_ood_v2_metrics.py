import math
import numpy as np
import pytest
from cvn_rl.experiments.r5c4_ood_v2 import metrics as m,reference_metrics as r
from cvn_rl.experiments.r5c4_ood_v2.reporting import uncertainty


def test_bernoulli_hand_example():
    p=np.full((2,2),.5); y=np.asarray([[0,1],[1,0]])
    result=m.score(p,y,'occupancy')
    assert result['bce']==pytest.approx(math.log(2))
    assert result['brier']==.25 and result['accuracy']==.5
    r.compare(p,y,'occupancy',result)


def test_listnet_entropy_and_flat_na():
    y=np.asarray([[.1,.3,.9],[.4,.4,.4]])
    p=1/(1+np.exp(-y))
    out=m.score(p,y,'dqi',True)
    assert out['listnet']==pytest.approx(out['entropy'])
    assert abs(out['ranking_kl'])<1e-12 and out['ranking_valid_rows']==1
    flat=m.score(np.full((2,3),.5),np.full((2,3),.5),'dqi',True)
    assert flat['mse']==0 and flat['spearman'] is None and flat['tieaware_top1'] is None
    assert flat['spearman_valid_rows']==0


def test_tie_aware_top1_and_constant_predictions():
    y=np.asarray([[1.,1.,0],[0.,1.,1.]])
    p=np.asarray([[.8,.9,.1],[.2,.2,.2]])
    result=m.score(p,y,'dqi',True)
    assert result['tieaware_top1']==.5 and result['spearman_valid_rows']==1


@pytest.mark.parametrize('kind',['dqi','occupancy'])
def test_independent_scorer_extremes_and_unequal_tail(kind):
    rng=np.random.default_rng(42)
    p=rng.random((23,10)); y=rng.random((23,10))
    if kind=='occupancy': y=y>=.5
    p[0]=0; p[1]=1
    scored=m.score(p,y,kind); r.compare(p,y,kind,scored)
    key='mse' if kind=='dqi' else 'bce'
    weighted=sum(m.score(p[i:i+7],y[i:i+7],kind)[key]*len(p[i:i+7]) for i in range(0,len(p),7))/len(p)
    assert weighted==pytest.approx(scored[key],abs=1e-12)


def test_markov_expected_reference_and_same_information():
    busy=.08/(.08+.12); idle=1-busy
    entropy=lambda p: -p*math.log(p)-(1-p)*math.log(1-p)
    assert idle*.92+busy*.88==pytest.approx(.904)
    assert idle*.92*.08+busy*.12*.88==pytest.approx(.0864)
    assert idle*entropy(.92)+busy*entropy(.12)==pytest.approx(.3140316195702363)
    states=np.ones((5300,10),bool)
    diagnostic=m.markov_diagnostic(np.full((2,10),.92),states,[200,210],1)
    assert diagnostic['conditional_excess_brier']==0 and diagnostic['bernoulli_kl']==0
    # d=1 at the update; later held slots propagate the same observed state.
    assert .6+(1-.6)*.8**1==pytest.approx(.92)
    assert .6+(0-.6)*.8**1==pytest.approx(.12)


def test_uncertainty_repeats_are_traces():
    stat=uncertainty([0,1,2,3,4])
    assert stat['n']==5 and stat['mean']==2 and stat['sd']==pytest.approx(math.sqrt(2.5))
    assert stat==uncertainty([0,1,2,3,4])
    assert uncertainty([1])['ci_low'] is None
