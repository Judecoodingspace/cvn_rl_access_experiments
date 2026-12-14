"""Meaningful causal-reservoir and model-identity checks for the OL adapter."""
import copy
import numpy as np
import pytest
import torch
from cvn_rl.experiments.r5c1_framework_v1.protocol import read,runtime,tree_hash
from cvn_rl.experiments.r5c1_ol_esn_v5.protocol import SPEC
from cvn_rl.experiments.r5c1_ol_esn_v5.engine import Learner,Agents


@pytest.fixture(scope='module')
def spec():
    runtime();return read(SPEC)


def learner(s):return Learner(66249211,s['recipe'],s['controls'],s['backbone'])


def test_exact_existing_encoder_formula_and_per_vehicle_isolation(spec):
    a=learner(spec);b=copy.deepcopy(a);x=np.random.default_rng(7).normal(size=(10,77)).astype(np.float32)
    for t in range(3):
        expected=b.core._encode_states(x,True)
        actual=np.stack([a.encode(v,t,x[v]) for v in range(10)])
        np.testing.assert_allclose(actual,expected,rtol=2e-6,atol=2e-6)
    previous=a.core.reservoir_states.copy();a.encode(3,4,x[3])
    np.testing.assert_array_equal(a.core.reservoir_states[np.arange(10)!=3],previous[np.arange(10)!=3])


def test_duplicate_or_old_turn_rejected(spec):
    a=learner(spec);x=np.zeros(77,np.float32);a.encode(0,200,x)
    with pytest.raises(ValueError):a.encode(0,200,x)
    with pytest.raises(ValueError):a.encode(0,199,x)


def test_reset_drops_history_but_preserves_fixed_matrices_and_readout(spec):
    a=learner(spec);x=np.ones(77,np.float32);first=a.encode(1,200,x)
    fixed=tree_hash([a.core.win,a.core.wres,a.core.q_net]);a.encode(1,201,x)
    a.reset_encoder();np.testing.assert_array_equal(a.core.reservoir_states,np.zeros((10,128),np.float32))
    np.testing.assert_array_equal(a.encode(1,200,x),first)
    assert tree_hash([a.core.win,a.core.wres,a.core.q_net])==fixed and a.encoder_calls==1


def test_initialization_reproducible_raw_fields_retained_and_recipe_unchanged(spec):
    a=learner(spec);b=learner(spec)
    assert tree_hash([a.core.win,a.core.wres,a.core.q_net,a.core.target_net])==tree_hash([b.core.win,b.core.wres,b.core.q_net,b.core.target_net])
    x=np.arange(77,dtype=np.float32)/77;z=a.encode(0,200,x)
    np.testing.assert_array_equal(z[:77],x)
    assert z.shape==(205,) and a.core.train_dim==205 and a.core.input_dim==77
    assert a.core.optimizer.param_groups[0]['lr']==spec['recipe']['proposed_shared']['lr']
    assert a.core.gamma==spec['recipe']['proposed_shared']['gamma'] and a.core.q_head=='linear'


def test_evaluation_clone_owns_its_hidden_state(spec):
    a=Agents(66249211,spec['recipe'],spec['controls'],spec['backbone'])
    a.members[0].encode(0,200,np.ones(77,np.float32));before=tree_hash(a)
    b=a.evaluation_clone(66249101,1200);b.reset();b.members[0].encode(0,200,np.zeros(77,np.float32))
    assert tree_hash(a)==before
    assert not np.shares_memory(a.members[0].core.reservoir_states,b.members[0].core.reservoir_states)
    assert a.members[0].core.q_net.head.weight.data_ptr()!=b.members[0].core.q_net.head.weight.data_ptr()
