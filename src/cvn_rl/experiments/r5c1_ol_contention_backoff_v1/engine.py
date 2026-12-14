from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from ..r5c1_framework_v1.schemas import frozen
from ..r5c1_framework_v1.protocol import tree_hash
from ..r5c1_framework_v3.engine import Engine as SafetyEngine
from ..r5c1_framework_v2_candidate.protection import nominal_mask
from ..r5c1_framework_diagnosis_v1.controls import candidate_mask
from ..r5c1_common_mac_induced_v1.engine import Engine as CommonEngine,build as common_build,common_proxy


class Engine(CommonEngine):
    def start(self,*args,**kwargs):
        super().start(*args,**kwargs)
        self.cooldown=np.zeros((10,10),int);self.feedback_cutoff=-1
        self.backoff_contexts=0;self.backoff_fallbacks=0

    def decision_context(self,view,vehicle,free,position):
        if self.feedback_cutoff>=view.t:raise AssertionError('noncausal grant feedback')
        ctx=SafetyEngine.decision_context(self,view,vehicle,free,position)
        local=np.array(ctx.local_mask,copy=True);safe=local.copy()
        legal=np.flatnonzero(local[1:]);allowed=legal[self.cooldown[vehicle,legal]==0]
        if len(allowed):
            local[1:]=False;local[1+allowed]=True
            self.backoff_contexts+=int(len(allowed)<len(legal))
        elif len(legal):self.backoff_fallbacks+=1
        ctx=replace(ctx,local_mask=frozen(local),mask=frozen(nominal_mask(local,'A')))
        ctx=candidate_mask(ctx,'A',self.cqi_reference,self.bandwidth,ol_keep=2)
        assert not np.any(ctx.local_mask & ~safe)
        obs=np.zeros(77,np.float32);obs[10:20]=self.guide.theta
        self.env.mac_contexts[vehicle]=SimpleNamespace(t=ctx.t,mask=ctx.mask,observation=obs,sensed_busy=ctx.sensed_busy)
        self.env.mac_proxy[vehicle]=common_proxy(view,self.guide.theta,self.cqi_reference,self.bandwidth,vehicle)
        return ctx

    def step(self):
        self.cooldown=np.maximum(self.cooldown-1,0)
        event=super().step()
        if self.t>self.passive:
            for v in np.flatnonzero(event['contention_lost']):
                m=self.last_proposals[v].channel
                if m<0:raise AssertionError('lost contention without a request')
                # Set after execution, consume only next slot; 2 or 3 slots by private VT ID.
                self.cooldown[v,m]=3+int(v%2)
            self.feedback_cutoff=self.t-1
            self.signal('own_MAC_grant_feedback_bits',10)
        return event

    def policy_hash(self):
        return tree_hash(dict(base=super().policy_hash(),backoff='own_grant_2or3_slots_keep2_v1'))


def build(root):
    e=common_build('A2',root);e.__class__=Engine
    return e
