"""Frozen v1 causal step with explicit v3 context and occupancy-clock hooks."""
import time
import numpy as np
from ..r5c1_framework_v1.schemas import ActionProposal, PendingTransition
from ..r5c1_framework_v1.transitions import terminal_context
from ..r5c1_framework_v1.mac import order
from ..r5c1_framework_v1.metrics import Counters
from ..r5c1_framework_v1.induced import historical_sum

class CollectorStep:
    def step(self):
        if self.t>=self.slots or self.har_remaining:
            raise RuntimeError('episode exhausted or HAR block pending')
        t=self.t; active=t>=self.passive
        if self.score_start==t:
            self.scored=Counters(self.env.inventory())
        self.env.begin(t,active)
        started=time.perf_counter(); view=self.measurements.at(t); self.guide.update(view,active)
        self.timing('measurement_prediction',started)
        if t:
            self.signal('past_BS_PU_records',10 if self.row!='B1' else 0)
            self.signal('reference_pilot_measurements',100 if self.row!='A1' else 0)
        if active and self.panel=='A':
            self.signal('current_noisy_sensing_bits',100)
        if self.row!='A1' and t%10==0:
            self.signal('received_cap_values',100)
        if self.row!='A1' and t%100==0:
            self.signal('CAM_reports',10)
        if self.row in ['A2','B2']:
            if t>=50:
                self.signal('theta_broadcast_payload_bits',10*8)
            if t>=200 and t%10==0:
                self.signal('DQI_rho_timestamp_payload_bits',10*32+10*32+32)
        if active and self.panel=='B':
            self.signal('UL_coordinated_turns',10)
            self.signal('UL_free_set_bits_exposed',100)
        free=np.ones(10,bool); contexts=[None]*10; proposals=[ActionProposal() for _ in range(10)]
        if active:
            started=time.perf_counter()
            ids=list(order(t)) if self.panel=='B' else list(range(10))
            if self.panel=='A':
                for position,v in enumerate(ids):
                    ctx=self.decision_context(view,v,free,position)
                    contexts[v]=ctx
                    if self.pending[v] is not None:
                        self.agents.observe(self.pending[v].complete(ctx)); self.pending[v]=None
            # UL contexts must be built at their actual turn, after preceding selections.
            if self.panel=='A':
                start_update=time.perf_counter()
                if self.training:
                    self.agents.learn(self.controlled)
                self.timing('learner',start_update)
            for position,v in enumerate(ids):
                if self.panel=='B':
                    contexts[v]=self.decision_context(view,v,free,position)
                    if self.pending[v] is not None:
                        self.agents.observe(self.pending[v].complete(contexts[v])); self.pending[v]=None
                agent=self.agents.member(v)
                if self.row=='A1':
                    online_start=time.perf_counter(); agent.update_online(contexts[v].active_index)
                    self.timing('induced_online',online_start)
                    proposal=agent.select(contexts[v],agent.predict())
                else:
                    proposal=agent.select(contexts[v])
                if not -1<=proposal.channel<10 or not contexts[v].local_mask[proposal.channel+1]:
                    raise ValueError('policy requested an illegal channel')
                expected=0 if proposal.channel<0 else (1+2*proposal.channel if self.row=='A2' else
                         2+2*proposal.channel if self.row=='B2' else proposal.channel+1)
                if proposal.action!=expected:
                    raise ValueError('policy local/nominal action encoding mismatch')
                proposals[v]=proposal
                if self.panel=='B' and proposal.channel>=0 and proposal.power_mw>0:
                    free[proposal.channel]=False
            self.timing('selection_scheduling',started)
        started=time.perf_counter(); event=self.env.execute(t,proposals); self.timing('physical_execution',started)
        event['legal_channels']=np.array([int(c.local_mask.sum())-1 if c is not None else 0 for c in contexts])
        event['positions']=np.array([ids.index(v) if active else -1 for v in range(10)])
        timing=self.costs.setdefault('MAC_power_wrapper',{'seconds':0.,'calls':0})
        timing['seconds']+=self.env.last_control_seconds; timing['calls']+=1
        if self.row=='A1':
            self.signal('successful_PHY_ACKs',int(np.sum(event['served_bits']>0)))
            ack=np.zeros((10,10),bool)
            for v,p in enumerate(proposals):
                if p.channel>=0 and event['served_bits'][v]>0:
                    ack[v,p.channel]=True
            values=historical_sum(event['busy'],ack)
            for a,x in zip(self.agents.members,values):
                a.feedback(x)
        if active:
            for v in range(10):
                self.pending[v]=PendingTransition(v,contexts[v],proposals[v],float(event['reward'][v]),
                                                 float(event['executed_mw'][v]),bool(event['clip'][v]))
            terminal=t==self.slots-1
            if terminal:
                for v,pending in enumerate(self.pending):
                    self.agents.observe(pending.complete(terminal_context(contexts[v]),True))
                self.pending=[None]*10
            if self.training:
                self.controlled+=1
                if self.panel=='B' or terminal:
                    start_update=time.perf_counter(); self.agents.learn(self.controlled); self.timing('learner',start_update)
        self.t+=1; self.total.add(event)
        if self.scored is not None:
            self.scored.add(event)
        if self.training and self.row=='B1' and self.t==self.slots and self.controlled%5000==0:
            self.har_target=1000 if self.controlled==5000 else 100
            self.har_remaining=10*self.har_target; self.har_vehicle=0
        self.last_contexts=contexts; self.last_proposals=proposals
        return event
