"""Changed scientific semantics, checkpoint conflicts and manual launch guards."""
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
import torch
from cvn_rl.experiments.r5c1_framework_v1.schemas import DecisionContext,CompletedTransition,ActionProposal
from cvn_rl.experiments.r5c1_framework_v2_candidate.protection import nominal_mask
from cvn_rl.experiments.r5c1_framework_diagnosis_v1.controls import candidate_mask,service_proxy
from cvn_rl.experiments.r5c1_framework_v4.controls import adapt_context
from cvn_rl.experiments.r5c1_framework_v4.engine import Learner
from cvn_rl.experiments.r5c1_framework_v4.protocol import specification,ROOT
from cvn_rl.experiments.r5c1_framework_v3_continue.runner import copy_verified


def context(panel='A',vehicle=0):
    o=np.zeros(77 if panel=='A' else 88,np.float32)
    o[10:20]=.8;o[20:30]=.5;o[57:67]=.05;o[54]=(vehicle+.5)/10;o[42]=1
    local=np.ones(11,bool);local[3]=False
    return DecisionContext(vehicle,210,10,1000,o,nominal_mask(local,panel),local,np.zeros(10,bool),True,o[57:67].copy())


def test_OL_exact_frozen_candidate_and_private_diversity():
    s=specification();sets=[]
    for v in range(10):
        c=context('A',v);original=c.observation.copy()
        actual=adapt_context(c,'A',100.,[10]*10,s['controls']);expected=candidate_mask(c,'A',100.,[10]*10)
        assert np.array_equal(actual.mask,expected.mask) and actual.local_mask.sum()==3
        assert np.array_equal(c.observation,original) and not np.any(actual.local_mask & ~c.local_mask)
        sets.append(tuple(np.flatnonzero(actual.local_mask)))
    assert len(set(sets))>1


def test_UL_guarded_service_floor_free_set_and_sensing_independence():
    s=specification();c=context('B');o=c.observation.copy();o[57:67]=1e-6;o[57]=.1;c=replace(c,observation=o)
    r=adapt_context(c,'B',100.,[10]*10,s['controls']);assert r.local_mask[1] and r.local_mask.sum()==2
    assert np.array_equal(r.mask,adapt_context(replace(c,sensed_busy=~c.sensed_busy),'B',100.,[10]*10,s['controls']).mask)
    l=c.local_mask.copy();l[1]=False
    r=adapt_context(replace(c,local_mask=l),'B',100.,[10]*10,s['controls'])
    assert not r.local_mask[1] and r.local_mask.sum()==l.sum()


def test_actual_requested_power_is_half_v3_and_OL_full_power():
    s=specification()
    for row,panel,expected in [('A2','A',1.),('B2','B',.05*(.25+.75*.8)*.5)]:
        a=Learner(66239211,row,s['recipe'],s['controls']);a.eval_mode=True;c=context(panel)
        action=1 if panel=='A' else 2
        for p in a.core.q_net.parameters():p.data.zero_()
        a.core.q_net.net[-1].bias.data[action]=1
        p=a.select(c);assert p.channel==0 and np.isclose(p.power_mw,expected)


def test_replay_stores_changed_current_and_next_masks():
    s=specification();a=Learner(66239211,'B2',s['recipe'],s['controls'])
    c=context('B');o=c.observation.copy();o[57:67]=1e-6;o[57]=.1
    current=adapt_context(replace(c,observation=o),'B',100.,[10]*10,s['controls'])
    local=c.local_mask.copy();local[1]=False
    following=adapt_context(replace(c,local_mask=local),'B',100.,[10]*10,s['controls'])
    a.observe(CompletedTransition(0,current,ActionProposal(0,.01,2),.1,following,False))
    t=a.core.replay.data[-1]
    assert np.array_equal(t.action_mask,current.mask) and np.array_equal(t.next_action_mask,following.mask)
    assert t.action_mask[2] and not t.next_action_mask[2]


def test_copy_rejects_conflicting_reused_baseline(tmp_path):
    source=tmp_path/'old.json';dest=tmp_path/'new.json';source.write_text('a');dest.write_text('b')
    with pytest.raises(ValueError,match='conflicting'):copy_verified(source,dest)
    assert dest.read_text()=='b'


def test_cli_rejects_unapproved_budget_without_creating_run():
    p=subprocess.run([sys.executable,'scripts/r5c1_proposed_v4_20k.py','run','--until','30000'],cwd=ROOT,capture_output=True,text=True)
    assert p.returncode==2 and 'invalid choice' in p.stderr


def test_status_is_lightweight_and_two_streams_only():
    code="import sys;sys.path.insert(0,'src');from cvn_rl.experiments.r5c1_framework_v4.monitor import status;assert 'torch' not in sys.modules;assert set(status()['row_controlled'])=={'A2','B2'}"
    p=subprocess.run([sys.executable,'-c',code],cwd=ROOT,capture_output=True,text=True)
    assert p.returncode==0,p.stderr


def test_noaccess_survives_empty_feasible_set():
    s=specification()
    for panel in ['A','B']:
        c=context(panel);local=np.zeros(11,bool);local[0]=True
        r=adapt_context(replace(c,local_mask=local,has_queue=False),'A' if panel=='A' else 'B',100.,[10]*10,s['controls'])
        assert r.local_mask.sum()==1 and r.mask.sum()==1 and r.mask[0]
