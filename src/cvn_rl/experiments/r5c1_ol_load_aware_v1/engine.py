"""Private service shortlist discounted by causal, smoothed other-user load."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from ..r5c1_framework_v1.schemas import frozen
from ..r5c1_framework_v1.protocol import tree_hash
from ..r5c1_framework_v2_candidate.protection import nominal_mask
from ..r5c1_framework_v3.engine import Engine as SafetyEngine
from ..r5c1_framework_diagnosis_v1.controls import private_uniform,service_proxy
from ..r5c1_common_mac_induced_v1.engine import (
    Engine as CommonEngine,common_proxy,build as common_build,evaluation_clone,state_hash)

ALPHA=.2
BETA=1.


def shortlist(ctx,reference,bandwidth,other_load):
    """Never widens the physical/sensing/posterior safety mask."""
    local=np.array(ctx.local_mask,bool,copy=True);legal=np.flatnonzero(local[1:])
    score=service_proxy(ctx.observation,reference,bandwidth,'A')
    pressure=np.maximum(np.asarray(other_load,float),0)
    if pressure.shape!=(10,) or not np.isfinite(pressure).all():raise ValueError('invalid causal load')
    if len(legal):
        base=np.array([-np.log(private_uniform(ctx.vehicle,int(m))) for m in legal])
        keys=base*(1+BETA*pressure[legal])/np.sqrt(np.maximum(score[legal],.1))
        keep=legal[np.argsort(keys,kind='stable')[:2]]
        local[1:]=False;local[1+keep]=True
    local[0]=True
    if np.any(local & ~ctx.local_mask):raise AssertionError('safety expansion')
    return replace(ctx,local_mask=frozen(local),mask=frozen(nominal_mask(local,'A')))


class Engine(CommonEngine):
    def start(self,*args,**kwargs):
        super().start(*args,**kwargs)
        self.load_ema=np.zeros(10);self.own_ema=np.zeros((10,10));self.load_cutoff=-1

    def decision_context(self,view,vehicle,free,position):
        if self.variant=='static':return super().decision_context(view,vehicle,free,position)
        if self.load_cutoff>=view.t:raise AssertionError('noncausal load')
        ctx=SafetyEngine.decision_context(self,view,vehicle,free,position)
        ctx=shortlist(ctx,self.cqi_reference,self.bandwidth,
                      np.maximum(self.load_ema-self.own_ema[vehicle],0))
        obs=np.zeros(77,np.float32);obs[10:20]=self.guide.theta
        self.env.mac_contexts[vehicle]=SimpleNamespace(t=ctx.t,mask=ctx.mask,observation=obs,sensed_busy=ctx.sensed_busy)
        self.env.mac_proxy[vehicle]=common_proxy(view,self.guide.theta,self.cqi_reference,self.bandwidth,vehicle)
        return ctx

    def step(self):
        if self.variant=='load_aware' and self.t>0:
            # env.load is the published request count/10 from the LAST slot.
            # Each vehicle subtracts only its own past requests, not others' identities.
            self.load_ema=(1-ALPHA)*self.load_ema+ALPHA*10*self.env.load
            self.own_ema*=(1-ALPHA)
            for v,p in enumerate(self.last_proposals):
                if p.channel>=0:self.own_ema[v,p.channel]+=ALPHA
            self.load_cutoff=self.t-1
        event=super().step()
        if self.variant=='load_aware' and self.t>self.passive:
            self.signal('existing_previous_slot_load_values_consumed',10)
        return event

    def policy_hash(self):
        return tree_hash(dict(base=super().policy_hash(),shortlist=self.variant,alpha=ALPHA,beta=BETA))


def build(root,variant):
    if variant not in ['static','load_aware']:raise ValueError('unregistered variant')
    e=common_build('A2',root);e.__class__=Engine;e.variant=variant
    return e


def evaluate(parent,physical,score_slots=2500):
    from ..r5c1_framework_v3.engine import frozen_weights,audit_event
    from ..r5c1_framework_v1.metrics import independent_reduce
    before=state_hash(parent);clone=evaluation_clone(parent,physical);clone.__class__=Engine
    clone.variant=parent.variant;clone.start(physical,500+score_slots,200,500,'load_aware_technical_validation')
    weights=frozen_weights(clone);events=[];per_vehicle=np.zeros(10)
    while clone.t<clone.slots:
        event=clone.step();audit_event(clone,event)
        if clone.t>500:events.append(event);per_vehicle+=event['served_bits']
    score=clone.scored.export();independent=independent_reduce(events,score['queue_start'])
    assert independent['counts']==score['counts'] and np.isclose(independent['served_bits'],score['served_bits'],rtol=1e-12)
    assert weights==frozen_weights(clone) and before==state_hash(parent)
    assert not any(e['reassigned'].any() for e in events)
    return dict(variant=parent.variant,controlled=parent.controlled,score=score,physical_hash=clone.physical_hash,
        per_vehicle_goodput=(per_vehicle/(score_slots*.001*1e6)).tolist(),
        empty_usable_channel_slots=sum(e['empty_usable_channels'] for e in events),
        Q_updates=0,parent_unchanged=True,extra_current_information=False)
