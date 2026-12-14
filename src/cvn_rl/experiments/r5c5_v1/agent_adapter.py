"""Actual B1 CPU decisions and per-slot replay around the shared DDQN kernel."""
import copy
import hashlib
import numpy as np
import torch
from cvn_rl.agents.shared_multi import SharedDQNAgent
from cvn_rl.agents.torch_agents import Transition
from . import protocol
from .schema import state_spec
from . import workloads
from .predictors import checked_device,parameter_hash


def array_hash(value):return hashlib.sha256(np.asarray(value,dtype=np.float32).tobytes()).hexdigest()


class ArrayReplay:
    """Bounded indexed ring; no deque traversal on each random sample."""
    def __init__(self,capacity,dim,actions,rng):
        self.capacity,self.dim,self.actions,self.rng=capacity,dim,actions,rng
        self.count=self.cursor=0;self.allocated=0;self.arrays=None

    def __len__(self):return self.count

    def _grow(self):
        size=min(self.capacity,max(1024,self.allocated*2))
        shapes={'state':(size,self.dim),'next_state':(size,self.dim),'action_mask':(size,self.actions),
                'next_action_mask':(size,self.actions),'action':(size,),'reward':(size,),'done':(size,)}
        arrays={k:np.empty(s,dtype=bool if k in {'action_mask','next_action_mask','done'} else
                           np.int64 if k=='action' else np.float32) for k,s in shapes.items()}
        if self.arrays:
            for key in arrays:arrays[key][:self.count]=self.arrays[key][:self.count]
        self.arrays=arrays;self.allocated=size

    def add(self,transition):
        if self.count==self.allocated and self.allocated<self.capacity:self._grow()
        for key,array in self.arrays.items():array[self.cursor]=getattr(transition,key)
        self.cursor=(self.cursor+1)%self.capacity;self.count=min(self.count+1,self.capacity)

    def sample(self,size):
        indices=self.rng.choice(self.count,size=size,replace=False)
        return [Transition(**{k:a[i] for k,a in self.arrays.items()}) for i in indices]


class AgentAdapter:
    def __init__(self,entry,name,n,m,seed,*,training_device,eval_mode=False,audit=None):
        if name not in protocol.AGENTS:raise ValueError('unknown backbone')
        self.entry,self.name,self.n,self.m,self.seed=entry,name,n,m,seed
        self.schema=state_spec(m);self.audit=audit
        self.eval_mode=eval_mode;self.frames=None;self.settled=None;self.current_slot=None
        settings=entry['agent_settings'][name];common=entry['rl_common']
        self.esn=name=='proposed_esn_ddqn'
        self.core=SharedDQNAgent(name,m,n,seed,double_q=True,esn=self.esn,q_head=settings['q_head'],
            learning_rate=settings['learning_rate'],gamma=common['gamma'],
            **({k:settings[k] for k in ('reservoir_size','reservoir_leak','reservoir_radius')} if self.esn else {}))
        self.core.device=checked_device(training_device)
        self.core._ensure_initialized(np.zeros((n,self.schema['input_dim']),np.float32))
        for attr,key in [('batch_size','batch_size'),('warmup','warmup_transitions'),('update_every','update_every_slots'),
                         ('target_update_every','target_update_every_slots'),('epsilon_start','epsilon_start'),
                         ('epsilon_end','epsilon_end'),('epsilon_decay_steps','epsilon_decay_slots')]:
            setattr(self.core,attr,common[key])
        self.core.optimizer=torch.optim.Adam(self.core.q_net.parameters(),lr=settings['learning_rate'],
            betas=tuple(common['adam_betas']),eps=common['adam_eps'],weight_decay=common['weight_decay'])
        self.core.replay=ArrayReplay(common['replay_capacity'],self.core.train_dim,self.core.num_actions,
            np.random.default_rng(np.random.SeedSequence([seed,0x524550])))
        self.local=copy.deepcopy(self.core.q_net).to('cpu').eval()
        for p in self.local.parameters():p.requires_grad_(False)
        self.exploration=np.random.default_rng(np.random.SeedSequence([seed,0x455850]))
        self.reservoir_updates=np.zeros(n,np.int64);self.decisions=0;self.transitions=0;self.updates=0;self.targets=0
        self.episode_slots=0

    def representation(self,observation,vt,*,advance,commit=False):
        obs=np.asarray(observation,np.float32)
        if obs.shape!=(self.schema['input_dim'],):raise ValueError('state schema mismatch')
        if not self.esn:return obs.copy()
        previous=self.core.reservoir_states[vt]
        encoded=previous
        if advance:
            _,encoded=workloads.representation(obs,previous,self.core.win,self.core.wres,self.core.reservoir_leak)
        if commit:
            if not advance:raise ValueError('cannot commit a busy reservoir')
            self.core.reservoir_states[vt]=encoded;self.reservoir_updates[vt]+=1
        return np.concatenate((obs,encoded)).astype(np.float32)

    def begin_slot(self,env,row,slot):
        states=[];masks=[];ready=[]
        for v in range(self.n):
            s,mask=env._snapshot(v,row)
            can_start=env.g.vt[v].active is None and not env.g.vt[v].pending
            mask=mask.copy()
            if not can_start:mask[1:]=False
            states.append(self.representation(s,v,advance=can_start));masks.append(mask);ready.append(can_start)
        if self.frames is not None:
            if self.settled is None or not self.settled['settled']:raise ValueError('replay requires settled outcome')
            self._replay(states,masks,done=False)
        self.frames=[dict(state=states[v],mask=masks[v],action=0,decision_id=None,ready=ready[v]) for v in range(self.n)]
        self.settled=None;self.current_slot=slot

    def select(self,state,mask,*,vt,slot,decision_id):
        if self.current_slot!=slot or self.frames[vt]['decision_id'] is not None or not self.frames[vt]['ready']:
            raise ValueError('duplicate/busy/misaligned decision')
        representation=self.representation(state,vt,advance=True,commit=True)
        epsilon=0. if self.eval_mode else self.core._epsilon()
        action=workloads.masked_action(self.local,representation,mask,self.exploration,epsilon)
        self.frames[vt].update(state=representation,mask=mask.copy(),action=action,decision_id=decision_id)
        self.decisions+=1
        return action

    def on_settled(self,outcome):
        if self.settled is not None or self.current_slot!=outcome['slot'] or not outcome['settled']:
            raise ValueError('duplicate/unsettled feedback')
        self.settled=outcome

    def _replay(self,next_states,next_masks,*,done):
        outcome=self.settled
        for v,frame in enumerate(self.frames):
            # A cancelled/deadline action remains requested; busy is zero and has no decision-ID.
            action=outcome['requested_actions'][v]
            if action!=frame['action'] or outcome['decision_ids'][v]!=frame['decision_id']:
                raise ValueError('decision-ID/requested-action feedback mismatch')
            if not self.eval_mode:
                self.core.replay.add(Transition(frame['state'].copy(),action,float(outcome['rewards'][v]),
                    next_states[v].copy(),done,frame['mask'].copy(),next_masks[v].copy()))
                self.transitions+=1
                if self.audit is not None:self.audit.append(dict(slot=outcome['slot'],vt=v,
                    decision_id=frame['decision_id'],action=action,effective_action=outcome['effective_actions'][v],
                    reason=outcome['cancel_reasons'][v] or outcome['forced_reasons'][v],reward=float(outcome['rewards'][v]),done=done,
                    state_sha256=array_hash(frame['state']),next_state_sha256=array_hash(next_states[v])))
        self.episode_slots+=1
        if not self.eval_mode:
            self.core.env_steps+=1
            if len(self.core.replay)>=max(self.core.warmup,self.core.batch_size) and self.core.env_steps%self.core.update_every==0:
                self.core._update_network();self.updates+=1
                self.local.load_state_dict(self.core.q_net.state_dict())
            if self.core.env_steps%self.core.target_update_every==0:
                self.core.target_net.load_state_dict(self.core.q_net.state_dict());self.targets+=1

    def finish_episode(self):
        if self.frames is None or self.settled is None:raise ValueError('missing final settled feedback')
        masks=[np.eye(1,self.core.num_actions,0,dtype=bool)[0] for _ in range(self.n)]
        self._replay([np.zeros(self.core.train_dim,np.float32) for _ in range(self.n)],masks,done=True)
        self.frames=self.settled=None

    def identity(self):
        return dict(kind='r5c5_policy_v1',name=self.name,n=self.n,m=self.m,schema=self.schema,
            input_branch='stress',agent_settings=self.entry['agent_settings'][self.name],rl_common=self.entry['rl_common'])

    def save(self,folder,*,dependencies,root):
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/'policy.pt'
        if path.exists():raise ValueError('policy overwrite forbidden')
        torch.save(dict(q={k:v.detach().cpu() for k,v in self.core.q_net.state_dict().items()},
            win=torch.from_numpy(self.core.win) if self.esn else None,
            wres=torch.from_numpy(self.core.wres) if self.esn else None),path)
        meta=self.identity()|dict(stage='pilot',research_evidence=False,weights_sha256=protocol.file_hash(path),
            parameter_hash=parameter_hash(self.core.q_net),dependencies=dependencies,seed=self.seed,
            train_slots=self.core.env_steps,updates=self.updates,transitions=self.transitions,
            resume_level='task_restart_from_seed',reservoir_runtime='reset_per_episode')
        meta['identity_hash']=protocol.digest(meta)
        protocol.write_json(folder/'policy_meta.json',meta,root)
        return meta

    def load(self,folder,*,dependencies):
        meta=protocol.read_json(folder/'policy_meta.json')
        if meta['identity_hash']!=protocol.digest({k:v for k,v in meta.items() if k!='identity_hash'}):raise ValueError('policy metadata hash')
        for k,v in self.identity().items():
            if meta.get(k)!=v:raise ValueError(f'policy compatibility {k}')
        if meta['dependencies']!=dependencies or meta['stage']!='pilot' or meta['research_evidence']:
            raise ValueError('pilot policy dependencies/stage mismatch')
        if protocol.file_hash(folder/'policy.pt')!=meta['weights_sha256']:raise ValueError('policy weight hash')
        # NumPy reservoir arrays are stored as tensors for weights-only loading.
        weights=torch.load(folder/'policy.pt',map_location='cpu',weights_only=True)
        self.core.q_net.load_state_dict(weights['q'],strict=True);self.core.target_net.load_state_dict(weights['q'],strict=True)
        self.local.load_state_dict(weights['q'],strict=True)
        if self.esn:
            if weights['win'].shape!=(self.core.reservoir_size,self.schema['input_dim']) or weights['wres'].shape!=(self.core.reservoir_size,self.core.reservoir_size):
                raise ValueError('reservoir shape mismatch')
            self.core.win=weights['win'].numpy().copy();self.core.wres=weights['wres'].numpy().copy()
            self.core.reservoir_states.fill(0)
        if parameter_hash(self.core.q_net)!=meta['parameter_hash']:raise ValueError('policy parameter hash')
        return meta
