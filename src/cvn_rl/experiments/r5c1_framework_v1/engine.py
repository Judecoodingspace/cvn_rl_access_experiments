"""Causal collector; finite episode resets and method-specific update clocks."""
from dataclasses import replace
import copy
import time
import numpy as np
from cvn_rl.simulation.revision_physics import generate
from .protocol import physical_entry, seed, tree_hash
from .schemas import ActionProposal, PendingTransition
from .induced import InducedLearner, historical_sum
from .har_ddpg import HARLearner
from .proposed import ProposedLearner
from .environment import AccessEnvironment
from .measurements import Measurements
from .observations import context
from .transitions import terminal_context
from .mac import order
from .metrics import Counters


class Agents:
    def __init__(self,row,root):
        self.row=row; self.root=root; self.eval_mode=False
        self.members=([InducedLearner(root,v) for v in range(10)] if row=='A1' else
                      [HARLearner(root,v) for v in range(10)] if row=='B1' else [ProposedLearner(root,row)])

    def member(self,v):
        return self.members[v] if len(self.members)==10 else self.members[0]

    def reset(self):
        if self.row=='A1':
            for a in self.members:
                a.reset_episode(self.eval_mode)

    def observe(self,tr):
        self.member(tr.vehicle).observe(tr)

    def learn(self,controlled):
        if self.row in ['A2','B2']:
            self.members[0].learn(controlled)
        elif self.row=='B1':
            for a in self.members:
                a.behavior_phase=controlled
                a.learn()

    def evaluation_clone(self,physical_seed,checkpoint):
        result=copy.deepcopy(self); result.eval_mode=True
        for v,a in enumerate(result.members):
            vehicle=v if len(result.members)==10 else 10
            a.eval_mode=True
            a.rng=np.random.default_rng(seed(self.root,self.row,vehicle,'explore',(physical_seed,checkpoint)))
            if self.row=='A1':
                a.sample_rng=np.random.default_rng(seed(self.root,self.row,v,'online',(physical_seed,checkpoint)))
                a.reset_episode(True)
            if self.row=='B1':
                a.behavior_phase=checkpoint
        return result


class Engine:
    def __init__(self,row,root,guidance,cqi_reference,training=True):
        if row not in ['A1','A2','B1','B2']:
            raise ValueError('unknown row')
        self.row=row; self.panel=row[0]; self.agents=Agents(row,root); self.guide=guidance
        self.cqi_reference=cqi_reference; self.training=training; self.controlled=0
        self.entry=physical_entry(); self.pending=[None]*10; self.t=0; self.env=None
        self.har_remaining=0; self.har_vehicle=0; self.har_target=0
        self.costs={}; self.episode_index=0; self.signal_requirements={}

    def start(self,physical_seed,slots=5200,passive=200,score_start=None,split=None):
        if slots<=passive or passive<0 or (score_start is not None and not passive<=score_start<slots):
            raise ValueError('invalid passive/score episode boundaries')
        if self.har_remaining:
            raise RuntimeError('finish the registered HAR block before next physical episode')
        self.physical_seed=int(physical_seed); self.slots=slots; self.passive=passive
        self.score_start=score_start; self.split=split or ('train' if self.training else 'evaluation')
        start=time.perf_counter(); bundle=generate(self.entry,physical_seed,slots,10,self.split)
        self.physical_hash=bundle.physical_hash(); self.timing('physical_generation',start)
        self.env=AccessEnvironment(bundle,self.panel); self.measurements=Measurements(bundle,self.cqi_reference)
        self.guide.reset(); self.agents.reset(); self.pending=[None]*10; self.t=0; self.episode_index+=1
        self.total=Counters(self.env.inventory()); self.scored=None

    def timing(self,key,start):
        entry=self.costs.setdefault(key,{'seconds':0.,'calls':0})
        entry['seconds']+=time.perf_counter()-start; entry['calls']+=1

    def signal(self,key,count):
        self.signal_requirements[key]=self.signal_requirements.get(key,0)+int(count)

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
            if t>=50 and t%10==0:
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
                    ctx=context(self.row,self.env,view,self.guide,v,free,position,t-self.passive,self.controlled)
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
                    contexts[v]=context(self.row,self.env,view,self.guide,v,free,position,t-self.passive,self.controlled)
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
        return event

    def drain_har(self,limit=100):
        count=min(limit,self.har_remaining); start=time.perf_counter()
        for _ in range(count):
            done=10*self.har_target-self.har_remaining
            self.har_vehicle=done//self.har_target
            self.agents.members[self.har_vehicle].har_step(); self.har_remaining-=1
        self.timing('HAR_block',start)
        return count

    def run(self,physical_slots=None):
        end=self.slots if physical_slots is None else min(self.slots,self.t+physical_slots)
        while self.t<end:
            self.step()
        return self.scored.export() if self.scored is not None else self.total.export()

    def __getstate__(self):
        state=dict(self.__dict__)
        if self.env is not None:
            state['env']=copy.copy(self.env); state['env'].bundle=None
            state['measurements']=copy.copy(self.measurements); state['measurements'].bundle=None
        return state

    def __setstate__(self,state):
        self.__dict__.update(state)
        if self.env is not None:
            bundle=generate(self.entry,self.physical_seed,self.slots,10,self.split)
            if bundle.physical_hash()!=self.physical_hash:
                raise ValueError('regenerated physical episode changed')
            self.env.bundle=bundle; self.measurements.bundle=bundle

    def training_hash(self):
        return tree_hash(self.agents)

    def policy_hash(self):
        """Evaluation identity survives removal of training-only replay/optimizers."""
        states=[]
        for a in self.agents.members:
            if self.row=='A1':
                states.append({'Q':a.table,'predictor':a.model.state_dict(),
                               'online_optimizer':a.optimizer.state_dict(),'torch_rng':a.torch_rng})
            elif self.row=='B1':
                states.append({name:getattr(a,name).state_dict() for name in
                               ['har','actor','critic','target_actor','target_critic']})
            else:
                states.append({'online':a.core.q_net.state_dict(),'target':a.core.target_net.state_dict()})
        guidance={name:getattr(self.guide,name).state_dict() if getattr(self.guide,name) is not None else None
                  for name in ['pu_model','mcp_model']}
        dqi=self.guide.dqi_model
        guidance['DQI']=dqi.model.state_dict() if hasattr(dqi,'model') else type(dqi).__name__
        return tree_hash({'row':self.row,'root':self.agents.root,'controlled':self.controlled,'weights':states,
                          'guidance':guidance,'MCP_scale':self.guide.mcp_scale,'CQI_scale':self.cqi_reference})
