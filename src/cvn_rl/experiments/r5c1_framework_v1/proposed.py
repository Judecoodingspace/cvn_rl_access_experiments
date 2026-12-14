"""Original plain DDQN update core with causal sequential collection."""
import numpy as np
import torch
from cvn_rl.agents.shared_multi import SharedDQNAgent
from cvn_rl.agents.torch_agents import Transition
from .protocol import initialized, seed
from .schemas import ActionProposal


class ProposedLearner:
    def __init__(self, root, row):
        self.row = row; dimension = 77 if row == 'A2' else 88
        with initialized(seed(root,row)):
            self.core = SharedDQNAgent(row,10,10,seed(root,row),double_q=True,esn=False)
            self.core.device = torch.device('cpu')
            self.core._ensure_initialized(np.zeros((10,dimension),np.float32))
        self.rng = np.random.default_rng(seed(root,row,purpose='explore'))
        self.core.rng = np.random.default_rng(seed(root,row,purpose='replay'))
        self.core.replay.rng = self.core.rng
        self.eval_mode = False; self.last_clock = 0; self.updates = 0

    def select(self, context):
        with torch.no_grad():
            q = self.core.q_net(torch.tensor(context.observation.copy())[None])[0].numpy()
        q[~context.mask] = -np.inf
        epsilon = .25+min(context.global_controlled/10000,1)*(.02-.25)
        action = int(self.rng.choice(np.flatnonzero(context.mask))) if not self.eval_mode and self.rng.random()<epsilon else int(q.argmax())
        channel = (action-1)//2 if action else -1
        power = 0. if not action else (1. if self.row=='A2' else float(context.cap_mw[channel]))
        return ActionProposal(channel,power,action)

    def observe(self, tr):
        if not self.eval_mode:
            self.core.replay.add(Transition(tr.context.observation.copy(),tr.proposal.action,tr.reward,
                tr.next_context.observation.copy(),tr.terminal,tr.context.mask.copy(),tr.next_context.mask.copy()))

    def learn(self, controlled):
        if self.eval_mode or controlled <= self.last_clock:
            return
        self.last_clock = controlled; self.core.env_steps = controlled
        if len(self.core.replay)>=128 and controlled%4==0:
            self.core._update_network(); self.updates += 1
        if controlled%200==0:
            self.core.target_net.load_state_dict(self.core.q_net.state_dict())
