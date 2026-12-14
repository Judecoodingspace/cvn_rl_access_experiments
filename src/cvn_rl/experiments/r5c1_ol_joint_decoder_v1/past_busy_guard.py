"""An isolated extra guard; it consumes only the already available t-1 PU record."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from ..r5c1_framework_v1.schemas import frozen
from ..r5c1_framework_v1.protocol import tree_hash
from ..r5c1_framework_v2_candidate.protection import nominal_mask
from ..r5c1_framework_v3.engine import Engine as SafetyEngine
from ..r5c1_common_mac_induced_v1.engine import common_proxy
from .engine import Engine as JointEngine,build as joint_build


class Engine(JointEngine):
    def decision_context(self,view,vehicle,free,position):
        assert view.cutoff==view.t-1
        ctx=SafetyEngine.decision_context(self,view,vehicle,free,position)
        local=ctx.local_mask.copy()
        if len(view.idle_history):local[1:] &= view.idle_history[-1].astype(bool)
        ctx=replace(ctx,local_mask=frozen(local),mask=frozen(nominal_mask(local,'A')))
        obs=np.zeros(77,np.float32);obs[10:20]=self.guide.theta
        self.env.mac_contexts[vehicle]=SimpleNamespace(t=ctx.t,mask=ctx.mask,observation=obs,sensed_busy=ctx.sensed_busy)
        self.env.mac_proxy[vehicle]=common_proxy(view,self.guide.theta,self.cqi_reference,self.bandwidth,vehicle)
        return ctx

    def step(self):
        event=super().step()
        if self.t>self.passive:self.signal('shared_previous_PU_busy_mask_payload_bits',10)
        return event

    def policy_hash(self):
        return tree_hash(dict(base=super().policy_hash(),guard='previous_busy_one_slot_hold_shared_v1',private_truncation=False))


def build(row,root):
    e=joint_build(row,root);e.__class__=Engine
    e.controls['OL_keep']=10
    if row=='A2':e.agents.members[0].controls['OL_keep']=10
    return e
