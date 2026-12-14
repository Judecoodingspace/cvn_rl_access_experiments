from pathlib import Path
from types import SimpleNamespace
import numpy as np
from test_r5c1_mac_probe_v1 import fixture
from cvn_rl.experiments.r5c1_common_mac_ddqn_v1.protocol import ROOT,read,specification
from cvn_rl.experiments.r5c1_common_mac_ddqn_v1.engine import build
from cvn_rl.experiments.r5c1_common_mac_induced_v1.engine import Environment
from cvn_rl.experiments.r5c1_framework_v1.schemas import ActionProposal
from cvn_rl.experiments.r5c1_framework_v1.transitions import terminal_context


def test_fixed_v4_recipe_controls_and_fresh_DDQN():
    s=specification();prior=read(ROOT/s['recipe_reference']);e=build('A2',66269211)
    assert e.recipe==prior['recipe'] and e.controls==prior['controls']
    a=e.agents.members[0]
    assert a.updates==0 and len(a.core.replay)==0
    assert a.core.gamma==.97 and all(g['lr']==.0003 for g in a.core.optimizer.param_groups)


def test_same_validation_and_trace_budget_as_completed_Induced():
    s=specification();a=read(ROOT/s['common_MAC_reference'])
    for k in ['policy_root','train_seeds','episode_controlled','episode_passive','target','evaluation']:
        assert s[k]==a[k]
    assert s['training_repeats']==1 and s['fresh_initialization']


def test_nominal_request_credit_survives_only_arbitration():
    env,contexts,_,bits=fixture();env.__class__=Environment
    for c in contexts:
        c.observation=np.zeros(77);c.observation[10:20]=.6;c.sensed_busy=np.zeros(10,bool)
    env.mac_contexts=contexts;env.mac_proxy=bits
    requests=[ActionProposal(1,1.,3),ActionProposal(1,1.,3)]+[ActionProposal() for _ in range(8)]
    event=env.execute(0,requests)
    assert event['transmitted'][1] and event['contention_lost'][0]
    assert event['channels'][1]==1 and event['policy_requested_actions'][1]==3
    assert not event['reassigned'].any()


def test_terminal_transition_has_only_idle_action():
    from cvn_rl.experiments.r5c1_framework_v1.schemas import DecisionContext
    c=DecisionContext(0,1,1,1,np.ones(77),np.ones(21,bool),np.ones(11,bool),np.zeros(10,bool),True,np.ones(10))
    terminal=terminal_context(c)
    assert terminal.mask[0] and terminal.mask.sum()==1 and terminal.local_mask.sum()==1
    assert not terminal.observation.any()
