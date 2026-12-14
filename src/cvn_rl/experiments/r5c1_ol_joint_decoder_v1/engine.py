import time
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from ..r5c1_framework_v1.schemas import ActionProposal
from ..r5c1_framework_v1.protocol import tree_hash
from ..r5c1_framework_v1.induced import table_key
from ..r5c1_framework_v3.learners import piecewise
from ..r5c1_common_mac_induced_v1.engine import Engine as CommonEngine,build as common_build,evaluation_clone,state_hash
from .collector_step import JointCollector


def decode(values,masks):
    """Maximize sum of local action scores subject to one VT per channel; idle is optional."""
    values=np.asarray(values,float);masks=np.asarray(masks,bool)
    if values.shape!=masks.shape or values.ndim!=2 or not masks[:,0].all() or not np.isfinite(values).all():
        raise ValueError('invalid bids/masks')
    n,k=values.shape;m=k-1
    weights=np.zeros((n,m+n));weights[:,:m]=np.where(masks[:,1:],values[:,1:]-values[:,:1],-1e12)
    rows,cols=linear_sum_assignment(weights,maximize=True)
    actions=np.zeros(n,int)
    for v,c in zip(rows,cols):
        if c<m and weights[v,c]>=0:actions[v]=c+1
    assert all(masks[v,a] for v,a in enumerate(actions))
    assert len(set(actions[actions>0]))==int((actions>0).sum())
    return actions


class Engine(CommonEngine):
    def start(self,*args,**kwargs):
        super().start(*args,**kwargs)
        self.coordination_counts=dict(slots=0,preliminary_requests=0,preliminary_duplicate_requests=0,final_requests=0)

    def coordinate_requests(self,contexts):
        if self.panel!='A':raise ValueError('OL only')
        bids=[];masks=[]
        for v,ctx in enumerate(contexts):
            a=self.agents.member(v)
            if self.row=='A1':
                at=time.perf_counter();a.update_online(ctx.active_index);self.timing('induced_online',at)
                raw=a.table.get(table_key(ctx),np.zeros(11))
                scores=raw*np.r_[1.,1-a.predict()]
                if not a.eval_mode and a.rng.random()<.05:scores=a.rng.uniform(size=11)
                # Native A1 randomizes exact score ties; preserve stochastic tie resolution.
                scores=scores+a.rng.uniform(0,1e-10,size=11)
                masks.append(ctx.local_mask)
            else:
                with torch.no_grad():scores=a.core.q_net(torch.tensor(ctx.observation.copy())[None])[0].numpy()
                scores=np.r_[scores[0],scores[1::2]].astype(float)
                eps=piecewise(ctx.global_controlled,a.recipe['proposed_shared']['epsilon_knots'])
                if not a.eval_mode and a.rng.random()<eps:scores=a.rng.uniform(size=11)
                masks.append(ctx.local_mask)
            bids.append(scores)
        bids=np.array(bids);masks=np.array(masks);pre=np.argmax(np.where(masks,bids,-np.inf),axis=1)
        started=time.perf_counter();chosen=decode(bids,masks);self.timing('joint_decode_kernel',started)
        positive=pre[pre>0]
        self.coordination_counts['slots']+=1
        self.coordination_counts['preliminary_requests']+=int(len(positive))
        self.coordination_counts['preliminary_duplicate_requests']+=int(len(positive)-len(set(positive)))
        self.coordination_counts['final_requests']+=int((chosen>0).sum())
        self.signal('joint_decoder_legal_score_payload_bits',int(masks.sum())*(32+4))
        self.signal('joint_decoder_action_return_bits',40)
        self.last_joint=dict(preliminary=pre.copy(),chosen=chosen.copy(),masks=masks.copy())
        proposals=[]
        for v,action in enumerate(chosen):
            action=int(action);nominal=action if self.row=='A1' else (2*action-1 if action else 0)
            proposals.append(ActionProposal(action-1,float(action>0),nominal))
            if self.row=='A1':
                a=self.agents.members[v];raw=a.table.get(table_key(contexts[v]),np.zeros(11))
                a.decision_count+=1;a.negative_Q_choices+=int(raw[action]<0)
        return proposals

    def step(self):
        if not self.coordinated:return super().step()
        event=JointCollector.step(self);t=self.t-1
        if t and self.row=='A1':self.signal('reference_pilot_measurements_for_common_MAC',100)
        if t>=50:self.signal('common_MAC_H1_channel_predictions',10)
        if t>=self.passive:
            self.signal('common_MAC_queue_count_reports',10);self.signal('common_MAC_pending_bits_reports',10)
            self.signal('common_MAC_initial_grants',int(event['initial_grants'].sum()))
            assert not event['contention_lost'].any() and not event['reassigned'].any()
            for v,p in enumerate(self.last_proposals):
                assert event['policy_requested_actions'][v]==p.action
                if self.pending[v] is not None:assert self.pending[v].proposal.action==p.action
        return event

    def policy_hash(self):
        return tree_hash(dict(base=super().policy_hash(),joint_decoder=self.coordinated,identity='sum_native_local_action_scores_v1'))


def build(row,root,coordinated=True):
    e=common_build(row,root);e.__class__=Engine;e.coordinated=coordinated
    return e


def evaluate(parent,seed,score_slots=2500):
    from ..r5c1_framework_v3.engine import frozen_weights,audit_event
    from ..r5c1_framework_v1.metrics import independent_reduce
    before=state_hash(parent);e=evaluation_clone(parent,seed);e.__class__=Engine;e.coordinated=parent.coordinated
    e.start(seed,500+score_slots,200,500,'joint_decoder_technical_validation')
    weights=frozen_weights(e);qt=tree_hash([a.table for a in e.agents.members]) if e.row=='A1' else None
    events=[]
    while e.t<e.slots:
        event=e.step();audit_event(e,event)
        if e.t>500:events.append(event)
    result=e.scored.export();i=independent_reduce(events,result['queue_start'])
    assert i['counts']==result['counts'] and np.isclose(i['served_bits'],result['served_bits'],rtol=1e-12)
    if e.row=='A1':assert qt==tree_hash([a.table for a in e.agents.members])
    else:assert weights==frozen_weights(e)
    assert before==state_hash(parent)
    return dict(row=e.row,coordinated=e.coordinated,checkpoint=parent.controlled,score=result,physical_hash=e.physical_hash,
        coordinator=e.coordination_counts,signal_requirements=e.signal_requirements,Q_updates=0,parent_unchanged=True,
        limitation='new current-slot score exchange/coordinator; not a decentralized unchanged-MAC framework')
