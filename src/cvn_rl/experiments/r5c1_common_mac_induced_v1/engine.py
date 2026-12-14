"""One common scheduler score, separate native policy information and masks."""
import copy
from types import SimpleNamespace
from collections import deque
import numpy as np
import torch
from ..r5c1_framework_v1.environment import AccessEnvironment
from ..r5c1_framework_v1.schemas import ActionProposal
from ..r5c1_framework_v1.protocol import read,tree_hash
from ..r5c1_framework_v1.runner import prepared,paths
from ..r5c1_framework_v1.predictors import T00
from ..r5c1_framework_v3.engine import Engine as BaseEngine,frozen_weights
from ..r5c1_framework_v3.guidance import Guidance as BaseGuidance
from ..r5c1_framework_v4.engine import Agents as ProposedAgents
from ..r5c1_framework_v4.controls import adapt_context
from ..r5c1_framework_diagnosis_v1.controls import service_proxy
from ..r5c1_mac_guard_probe_v1.mac import execute as queue_execute
from .protocol import ROOT,specification


def common_proxy(view,theta,reference,bandwidth,vehicle):
    # Exactly the same numerical input precision and proxy as the v4 A2 probe.
    obs=np.zeros(77,np.float32);obs[10:20]=theta;obs[20:30]=view.prior_cqi[vehicle]
    return 1000*service_proxy(obs,reference,bandwidth,'A')


class Guidance(BaseGuidance):
    def update(self,view,active):
        if self.row=='A1':
            if view.cutoff!=view.t-1:raise ValueError('noncausal MAC measurement')
            if view.t>=50:
                with torch.no_grad():
                    self.theta=self.pu_model(torch.tensor(view.idle_history.T[:,:,None].copy(),dtype=torch.float32)).reshape(10).numpy()
                self.theta_source=view.t
        else:super().update(view,active)


class Environment(AccessEnvironment):
    def execute(self,t,proposals):
        nominal=[ActionProposal(p.channel,p.power_mw,0 if p.channel<0 else 1+2*p.channel) for p in proposals]
        event=queue_execute(self,t,nominal,self.mac_contexts,self.mac_proxy,'queue_only')
        event['policy_requested_actions']=np.array([p.action for p in proposals])
        if event['reassigned'].any():raise AssertionError('common MAC must not reassign')
        return event


class Engine(BaseEngine):
    def __init__(self,row,root,guide,reference,recipe,controls):
        if row not in ['A1','A2']:raise ValueError('OL only')
        super().__init__(row,root,guide,reference,recipe)
        self.controls=copy.deepcopy(controls)
        self.bandwidth=np.resize(np.asarray(self.entry['physics']['bandwidth_mhz']),10)
        if row=='A2':self.agents=ProposedAgents(row,root,recipe,controls)

    def start(self,*args,**kwargs):
        super().start(*args,**kwargs)
        self.env.__class__=Environment
        self.env.mac_contexts=[None]*10;self.env.mac_proxy=np.zeros((10,10))

    def decision_context(self,view,vehicle,free,position):
        ctx=super().decision_context(view,vehicle,free,position)
        if self.row=='A2':ctx=adapt_context(ctx,'A',self.cqi_reference,self.bandwidth,self.controls)
        proxy_obs=np.zeros(77,np.float32);proxy_obs[10:20]=self.guide.theta
        self.env.mac_contexts[vehicle]=SimpleNamespace(t=ctx.t,mask=ctx.mask,observation=proxy_obs,sensed_busy=ctx.sensed_busy)
        self.env.mac_proxy[vehicle]=common_proxy(view,self.guide.theta,self.cqi_reference,self.bandwidth,vehicle)
        return ctx

    def step(self):
        event=super().step();t=self.t-1
        if t and self.row=='A1':self.signal('reference_pilot_measurements_for_common_MAC',100)
        if t>=50:self.signal('common_MAC_H1_channel_predictions',10)
        if t>=self.passive:
            self.signal('common_MAC_queue_count_reports',10);self.signal('common_MAC_pending_bits_reports',10)
            self.signal('common_MAC_initial_grants',int(event['initial_grants'].sum()))
        return event

    def policy_hash(self):
        return tree_hash(dict(base=super().policy_hash(),controls=self.controls,MAC='common_queue_service_no_reassignment_v1'))


def build(row,root):
    spec=specification();v4=read(ROOT/spec['recipe_reference'])
    pu,mcp,scale,reference=prepared(paths(),True)
    guide=Guidance(row,T00() if row=='A2' else None,pu,mcp,scale)
    return Engine(row,root,guide,reference,v4['recipe'],v4['controls'])


def state_hash(engine):
    state=engine.__getstate__();state['costs']={}
    if 'preview' in state:
        state['preview']=dict(state['preview']);state['preview']['slot_wall_seconds']=0.
    if state['env'] is not None:state['env'].last_control_seconds=0.
    return tree_hash(state)


def evaluation_clone(parent,seed):
    thin=copy.copy(parent.agents);thin.members=[]
    for old in parent.agents.members:
        a=copy.copy(old)
        if parent.row=='A1':a.windows=deque(maxlen=2048);a.history=deque(maxlen=11)
        else:
            a.core=copy.copy(old.core);a.core.replay=copy.copy(old.core.replay);a.core.replay.data=deque();a.core.optimizer=None
        thin.members.append(a)
    clone=Engine.__new__(Engine);clone.__dict__.update(parent.__dict__)
    clone.agents=thin.evaluation_clone(seed,parent.controlled);clone.guide=copy.deepcopy(parent.guide)
    clone.training=False;clone.costs={};clone.signal_requirements={};clone.env=None
    clone.har_remaining=clone.har_target=0
    return clone


def evaluate(parent,seed,score=2500):
    before=state_hash(parent);clone=evaluation_clone(parent,seed)
    clone.start(seed,500+score,200,500,'common_mac_validation')
    table_before=tree_hash([a.table for a in clone.agents.members]) if parent.row=='A1' else None
    predictor_updates=sum(a.online_updates for a in clone.agents.members) if parent.row=='A1' else 0
    weights_before=frozen_weights(clone);result=clone.run()
    if parent.row=='A1':assert tree_hash([a.table for a in clone.agents.members])==table_before
    else:assert frozen_weights(clone)==weights_before
    assert state_hash(parent)==before
    return dict(row=parent.row,checkpoint=parent.controlled,seed=seed,score=result,
        physical_hash=clone.physical_hash,common_MAC='queue_service_no_reassignment',
        online_predictor_updates=sum(a.online_updates for a in clone.agents.members)-predictor_updates if parent.row=='A1' else 0,
        Q_updates=0,signal_requirements=clone.signal_requirements)
