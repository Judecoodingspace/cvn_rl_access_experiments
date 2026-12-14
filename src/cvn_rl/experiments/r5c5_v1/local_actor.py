"""Deployment-only frozen CPU actor: no target network, optimizer or replay."""
from types import SimpleNamespace
import numpy as np
import torch
from cvn_rl.agents.torch_agents import LinearQHead, MLPQNetwork
from . import protocol, workloads
from .schema import state_spec
from .predictors import parameter_hash


class FrozenLocalActor:
    def __init__(self, entry, folder, n, m, name, dependencies=None):
        self.entry, self.n, self.m, self.name = entry, n, m, name
        self.schema = state_spec(m)
        meta = protocol.read_json(folder/'policy_meta.json')
        if meta['identity_hash'] != protocol.digest({k:v for k,v in meta.items() if k!='identity_hash'}):
            raise ValueError('policy metadata hash')
        expected = dict(kind='r5c5_policy_v1', name=name, n=n, m=m, schema=self.schema,
            input_branch='stress', agent_settings=entry['agent_settings'][name], rl_common=entry['rl_common'])
        if any(meta.get(k)!=v for k,v in expected.items()): raise ValueError('policy compatibility')
        if dependencies is not None and meta['dependencies'] != dependencies: raise ValueError('policy dependencies')
        if meta['stage']!='pilot' or meta['research_evidence']: raise ValueError('pilot policy required')
        if protocol.file_hash(folder/'policy.pt') != meta['weights_sha256']: raise ValueError('policy weight hash')
        weights = torch.load(folder/'policy.pt',map_location='cpu',weights_only=True)
        self.esn = name=='proposed_esn_ddqn'
        settings = entry['agent_settings'][name]
        self.leak = settings.get('reservoir_leak',0.)
        size = settings.get('reservoir_size',0)
        dim = self.schema['input_dim']+size
        self.local = (LinearQHead(dim,self.schema['num_actions']) if self.esn else
                      MLPQNetwork(dim,self.schema['num_actions'])).eval()
        self.local.load_state_dict(weights['q'],strict=True)
        for p in self.local.parameters(): p.requires_grad_(False)
        if parameter_hash(self.local) != meta['parameter_hash']: raise ValueError('policy parameter hash')
        self.win = weights['win'].numpy().copy() if self.esn else None
        self.wres = weights['wres'].numpy().copy() if self.esn else None
        if self.esn and (self.win.shape!=(size,self.schema['input_dim']) or self.wres.shape!=(size,size)):
            raise ValueError('reservoir shape')
        self.states = np.zeros((n,size),np.float32)
        self.exploration = np.random.default_rng(20261015)
        self.meta = meta
        self.core = SimpleNamespace(device=torch.device('cpu'))
        self.eval_mode = True
        self.seed = meta['seed']
        self.audit = None
        self.decisions = self.episode_slots = self.transitions = self.updates = self.targets = 0
        self.reservoir_updates = np.zeros(n,np.int64)

    def encode(self,state,vt,commit=True):
        if not self.esn: return np.asarray(state,np.float32).copy()
        rep, encoded = workloads.representation(state,self.states[vt],self.win,self.wres,self.leak)
        if commit:
            self.states[vt] = encoded
            self.reservoir_updates[vt] += 1
        return rep

    def select(self,state,mask,*,vt,slot,decision_id,epsilon=0.):
        rep = self.encode(state,vt)
        action = workloads.masked_action(self.local,rep,mask,self.exploration,epsilon)
        self.decisions += 1
        return action

    def begin_slot(self,env,row,slot): pass
    def on_settled(self,outcome):
        if not outcome['settled']: raise ValueError('unsettled feedback')
        self.episode_slots += 1
    def finish_episode(self): pass
