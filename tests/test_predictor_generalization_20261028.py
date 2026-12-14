import numpy as np
import pytest
import torch
from cvn_rl.experiments.predictor_generalization_20261028 import data,metrics,models
from cvn_rl.experiments.predictor_generalization_20261028.verify import independent_targets


def test_hand_computable_losses():
    p=np.array([[.25,.75]]); y=np.array([[0.,1.]])
    for task in ['dqi','occupancy']:
        a=metrics.evaluate(p,y,task); b=metrics.independent(p,y,task)
        for k,v in b.items():
            assert a[k]==pytest.approx(v,abs=1e-12)
    assert metrics.independent(p,y,'occupancy')['bce']==pytest.approx(-np.log(.75))


def test_causal_window_and_markov_cannot_see_current_truth():
    a=np.random.default_rng(1).random((300,10))>.5
    b=a.copy(); b[200:]=~b[200:]
    assert np.array_equal(data.windows(a,50,[200]),data.windows(b,50,[200]))
    assert np.array_equal(metrics.causal_markov(a,[200]),metrics.causal_markov(b,[200]))
    with pytest.raises(ValueError):
        data.windows(a,200,[199])


def test_constant_rate_physical_target():
    rates=np.full((500,15,10),8.)
    z,y=independent_targets(rates,[200])
    expected=8/(1+np.exp((4-5)/2))
    assert np.allclose(z,expected)
    assert np.array_equal(y,np.ones((1,10),np.float32))


def test_physical_scaling_removes_small_coherence_denominator():
    f=np.zeros((5300,10,4),np.float32)
    f[:,:,2]=5; f[:,:,3]=.5
    s=models.fit_scaler([f],True)
    assert np.array_equal(np.asarray(s['std'])[3::4],np.full(10,.5))
    x=np.full((1,200,40),.75,np.float32)
    assert np.isfinite(models.transform(x,s)).all()


def test_frozen_readout_and_random_tie_ranking():
    m=models.CausalReadout(); state=models.freeze(m)
    p=models.infer(m,np.zeros((2,50,1),np.float32),'cpu')
    assert p.shape==(2,1)
    models.assert_frozen(m,state)
    y=np.array([[0.,1.,.5]])
    s=metrics.evaluate(np.full_like(y,.5),y,'dqi')
    assert s['meaningful_top1_random_tie_expectation']==pytest.approx(1/3)
    assert s['spearman'] is None


def test_markov_reference_uses_history_counts_only():
    past=np.ones((201,10),bool)
    probability=metrics.causal_markov(past,[200])
    assert np.allclose(probability,49.5/50)
