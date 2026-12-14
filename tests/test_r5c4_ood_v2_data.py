import math
import numpy as np
import pytest
from cvn_rl.experiments.r5c4_ood_v2 import data,targets
from cvn_rl.experiments.r5c4_ood_v2.protocol import context


def test_time_origin_and_geometry_boundary():
    x,v,s,m=data.geometry(941301,'M3')
    expected=int(np.random.default_rng(np.random.SeedSequence([941301,54004])).integers(0,4481))*10
    assert m['tau_slots']==expected
    roundoff=8*np.finfo(np.float64).eps*np.max(np.abs(x))
    assert np.allclose(np.diff(x[:,:,0],axis=0),v[:-1,:,0]*.001,atol=roundoff,rtol=0)
    assert s[2199]==60 and s[2200]==30 and s[3700]==120
    expected_start=np.asarray(m['x0'])+np.asarray(m['directions'])*(60/3.6*expected*.001)
    assert np.array_equal(x[0,:,0],expected_start)


def test_pu_prefix_and_parameter_response():
    c=context(True)
    base,bm=data.occupancy(c,941301,'R0')
    joint,jm=data.occupancy(c,941301,'J1')
    assert np.array_equal(base['idle'][:2700],joint['idle'][:2700])
    assert not np.array_equal(base['idle'][2700:],joint['idle'][2700:])
    p2,m2=data.occupancy(c,941301,'P2')
    assert m2['busy_fraction']>bm['busy_fraction']
    # First Markov transition uses last observed state and the registered random draw.
    u=data.rng(941301,54023).random((5300,10))[2700]
    previous_busy=~base['idle'][2699]
    expected_busy=np.where(previous_busy,u>=.12,u<.08)
    assert np.array_equal(joint['idle'][2700],~expected_busy)


def test_unused_exogenous_changes_and_bitpacking():
    c=context(True); idle,_=data.occupancy(c,941301,'R0')
    b,bm=data.exogenous(c,941301,'R0',idle['idle'])
    s,sm=data.exogenous(c,941301,'S1',idle['idle'])
    l,lm=data.exogenous(c,941301,'L2',idle['idle'])
    assert bm['sensing_hash']!=sm['sensing_hash'] and bm['arrival_hash']==sm['arrival_hash']
    assert bm['arrival_hash']!=lm['arrival_hash'] and bm['sensing_hash']==lm['sensing_hash']
    assert np.unpackbits(s['sensing_bits'],count=5300*15*10,bitorder='little').reshape(5300,15,10).shape==(5300,15,10)
    assert lm['arrival_fraction']>bm['arrival_fraction']


def test_formal_seed_refused_in_preflight():
    c=context(True)
    with pytest.raises(ValueError,match='seed'): data.occupancy(c,941401,'R0')


def test_target_future_cutoff_and_manual_constant_rate():
    rates=np.full((5300,15,10),8.)
    result=targets.build(rates,100.)
    # 32k bits / 8 Mbps = 4 ms; goodput = 8 /(1+exp((4-5)/2)).
    expected=np.float32(8/(1+math.exp(-.5)))
    assert np.array_equal(result['z'],np.full((5000,10),expected,dtype=np.float32))
    changed=rates.copy(); changed[5299]=100
    assert np.array_equal(targets.build(changed,100.)['z'],result['z'])
    changed[200:300]=1
    assert targets.build(changed,100.)['z'][0,0] != result['z'][0,0]
    assert targets.UPDATES[-1]+99==5289 and targets.DECISIONS[-1]+99==5298
