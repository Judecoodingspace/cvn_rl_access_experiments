import copy
import numpy as np
import torch
from cvn_rl.experiments.r5c1_ul_power075_v1.protocol import ROOT,read,specification
from cvn_rl.experiments.r5c1_ul_power075_v1.engine import build,check_power
from cvn_rl.experiments.r5c1_framework_v4.engine import build as old_build
from cvn_rl.experiments.r5c1_framework_v3.engine import frozen_weights
from cvn_rl.experiments.r5c1_framework_v1.schemas import DecisionContext


def test_only_internal_power_factor_changes_from_old_recipe():
    s=specification();old=read(ROOT/s['base_spec'])
    assert s['recipe']==old['recipe']
    controls=copy.deepcopy(s['controls']);controls['UL_power_factor']=.5
    assert controls==old['controls'] and s['train_seeds']==old['train_seeds']


def test_new_weights_and_empty_replay_same_initialization_as_control():
    s=specification();e=build('B2',66299211);old=old_build('B2',66299211,read(ROOT/s['base_spec']))
    assert frozen_weights(e)==frozen_weights(old) and e.policy_hash()!=old.policy_hash()
    assert e.agents.members[0].updates==0 and len(e.agents.members[0].core.replay)==0
    assert all(g['lr']==3e-4 for g in e.agents.members[0].core.optimizer.param_groups)


def test_common_cap_observation_unchanged_and_power_factor_used_once():
    e=build('B2',66299211);obs=np.zeros(88,np.float32);obs[10:20]=.8;cap=np.full(10,.2);obs[57:67]=cap
    mask=np.zeros(21,bool);mask[0]=True;mask[2]=True
    ctx=DecisionContext(0,2,2,2,obs,mask,np.ones(11,bool),np.zeros(10,bool),True,cap)
    a=e.agents.members[0];a.eval_mode=True
    a.core.q_net=torch.nn.Linear(88,21)
    with torch.no_grad():a.core.q_net.weight.zero_();a.core.q_net.bias.zero_();a.core.q_net.bias[2]=1
    p=a.select(ctx);e.last_contexts=[ctx];e.last_proposals=[p];check_power(e)
    assert p.action==2 and np.isclose(p.power_mw,.75*.2*(.25+.75*.8))
