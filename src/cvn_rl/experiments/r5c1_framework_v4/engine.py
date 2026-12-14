"""New method identity; original physical collector and DDQN update retained."""
import copy
from dataclasses import replace
import numpy as np
from ..r5c1_framework_v1.protocol import tree_hash
from ..r5c1_framework_v1.runner import prepared, paths
from ..r5c1_framework_v1.predictors import T00
from ..r5c1_framework_v3.engine import Engine as V3Engine, frozen_weights, audit_event
from ..r5c1_framework_v3.learners import Agents as V3Agents, ProposedLearner as V3Learner
from ..r5c1_framework_v3.guidance import Guidance
from .controls import adapt_context


class Learner(V3Learner):
    def __init__(self, root, row, recipe, controls):
        super().__init__(root,row,recipe); self.controls=copy.deepcopy(controls)

    def select(self, ctx):
        p=super().select(ctx)
        return replace(p,power_mw=p.power_mw*self.controls['UL_power_factor']) if self.row=='B2' else p


class Agents(V3Agents):
    def __init__(self,row,root,recipe,controls):
        if row not in ['A2','B2']: raise ValueError('v4 trains only the two changed proposed rows')
        self.row=row;self.root=root;self.eval_mode=False
        self.members=[Learner(root,row,recipe,controls)]


class Engine(V3Engine):
    def __init__(self,row,root,guide,reference,recipe,controls):
        super().__init__(row,root,guide,reference,recipe)
        self.controls=copy.deepcopy(controls)
        self.agents=Agents(row,root,recipe,controls)
        self.bandwidth=np.resize(np.asarray(self.entry['physics']['bandwidth_mhz']),10)

    def decision_context(self,view,vehicle,free,position):
        ctx=super().decision_context(view,vehicle,free,position)
        return adapt_context(ctx,self.panel,self.cqi_reference,self.bandwidth,self.controls)

    def policy_hash(self):
        return tree_hash({'method':'r5c1_mask_power_v4','v3':super().policy_hash(),'controls':self.controls})


def build(row,root,spec):
    pu,mcp,scale,reference=prepared(paths(),True)
    guide=Guidance(row,T00(),pu,mcp,scale)
    return Engine(row,root,guide,reference,spec['recipe'],spec['controls'])


def evaluate(parent,seed,score_slots=2500):
    before=parent.training_hash()
    clone=Engine.__new__(Engine);clone.__dict__.update(parent.__dict__)
    clone.agents=parent.agents.evaluation_clone(seed,parent.controlled)
    clone.guide=copy.deepcopy(parent.guide);clone.training=False;clone.costs={};clone.signal_requirements={}
    clone.har_remaining=clone.har_target=0;clone.env=None
    clone.start(seed,500+score_slots,200,500,'v4_validation')
    weights=frozen_weights(clone)
    result=clone.run()
    if frozen_weights(clone)!=weights or parent.training_hash()!=before:
        raise AssertionError('validation mutated learner weights or parent state')
    return {'row':parent.row,'checkpoint':parent.controlled,'seed':seed,'score':result,
            'physical_hash':clone.physical_hash,'control_cap_hash':clone.control_cap_hash,
            'costs':clone.costs,'signal_requirements':clone.signal_requirements,'online_updates':0}


def state_hash(engine):
    """Complete scientific restart state, excluding measured wall-clock fields."""
    state=engine.__getstate__();state['costs']={}
    if 'preview' in state:
        state['preview']=dict(state['preview']);state['preview']['slot_wall_seconds']=0.
    if state['env'] is not None:state['env'].last_control_seconds=0.
    return tree_hash(state)
