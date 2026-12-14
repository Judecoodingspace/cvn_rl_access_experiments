from collections import deque
import copy
import numpy as np
import torch
from torch import nn
from .har import HybridRepresentation, mlp
from .protocol import initialized, seed, torch_stream
from .schemas import ActionProposal


class HARLearner:
    def __init__(self, root, vehicle):
        with initialized(seed(root,'B1',vehicle)):
            self.har = HybridRepresentation()
            self.actor = nn.Sequential(mlp(54,8),nn.Tanh())
            self.critic = mlp(62,1)
            self.torch_rng = torch.get_rng_state().clone()
        self.target_actor = copy.deepcopy(self.actor); self.target_critic = copy.deepcopy(self.critic)
        for module in [self.target_actor, self.target_critic]:
            module.requires_grad_(False)
        self.har_optimizer = torch.optim.Adam(self.har.parameters(),lr=.001)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(),lr=.003)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(),lr=.003)
        self.rng = np.random.default_rng(seed(root,'B1',vehicle,'explore'))
        self.replay_rng = np.random.default_rng(seed(root,'B1',vehicle,'replay'))
        self.har_rng = np.random.default_rng(seed(root,'B1',vehicle,'har'))
        self.raw = deque(maxlen=10000); self.replay = deque(maxlen=10000)
        self.eval_mode = False; self.ddpg_updates = 0; self.har_updates = 0; self.last_losses = {}; self.drift = 0.
        self.behavior_phase = 0

    def select(self, context):
        # Step-zero validation explicitly evaluates the random warm-up policy.
        warm = context.global_controlled < 5000 if not self.eval_mode else self.behavior_phase < 5000
        legal = np.flatnonzero(context.local_mask)
        if warm:
            a = int(self.rng.choice(legal))
            return ActionProposal(a-1,float(self.rng.uniform()) if a else 0.,a)
        state = torch.tensor(context.observation.copy())[None]
        with torch.no_grad():
            latent = self.actor(state)[0].numpy()
            if not self.eval_mode:
                frac = min(max((context.global_controlled-5000)/294999,0),1)
                latent = np.clip(latent+self.rng.normal(0,.2-.18*frac,8),-1,1).astype(np.float32)
            tensor = torch.tensor(latent)
            a = self.har.nearest(tensor[:6],legal)
            power = float(self.har.decode(state,torch.tensor([a]),tensor[6:][None])[0]) if a else 0.
        return ActionProposal(a-1,power,a,latent.copy())

    def observe(self, tr):
        if self.eval_mode:
            return
        self.raw.append(tr)
        if tr.proposal.latent is not None:
            self.replay.append(tr)

    def batch(self, buffer, rng):
        ids = rng.choice(len(buffer),128,replace=len(buffer)<128)
        return [buffer[int(i)] for i in ids]

    @staticmethod
    def tensors(batch):
        return (torch.tensor(np.stack([t.context.observation for t in batch])),
                torch.tensor(np.stack([t.next_context.observation for t in batch])),
                torch.tensor([t.terminal for t in batch],dtype=torch.bool))

    def har_step(self):
        if self.eval_mode or not self.raw:
            return
        batch = self.batch(self.raw,self.har_rng)
        state,nxt,done = self.tensors(batch)
        action = torch.tensor([t.proposal.action for t in batch])
        power = torch.tensor([t.proposal.power_mw for t in batch],dtype=torch.float32)
        before = self.har.embedding.detach().clone()
        with torch_stream(self):
            self.har_optimizer.zero_grad(set_to_none=True)
            losses = self.har.loss_terms(state,action,power,nxt,done)
            loss = sum(losses)
            if not torch.isfinite(loss):
                raise ValueError('nonfinite HAR loss')
            loss.backward(); nn.utils.clip_grad_norm_(self.har.parameters(),5,error_if_nonfinite=True)
            self.har_optimizer.step()
        self.har_updates += 1
        self.drift += float((self.har.embedding.detach()-before).square().mean())
        self.last_losses.update(dict(zip(['reconstruction','KL','residual'],[float(x.detach()) for x in losses])))

    def learn(self):
        if self.eval_mode or len(self.replay)<128:
            return
        batch = self.batch(self.replay,self.replay_rng)
        state,nxt,done = self.tensors(batch)
        latent = torch.tensor(np.stack([t.proposal.latent for t in batch]),dtype=torch.float32)
        rewards = torch.tensor([t.reward for t in batch],dtype=torch.float32)
        with torch.no_grad():
            target = rewards+.9*(~done)*self.target_critic(torch.cat([nxt,self.target_actor(nxt)],-1)).squeeze(-1)
        prediction = self.critic(torch.cat([state,latent],-1)).squeeze(-1)
        loss = nn.functional.mse_loss(prediction,target)
        if not torch.isfinite(loss):
            raise ValueError('nonfinite DDPG loss')
        self.critic_optimizer.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(),5,error_if_nonfinite=True); self.critic_optimizer.step()
        self.critic.requires_grad_(False)
        actor_loss = -self.critic(torch.cat([state,self.actor(state)],-1)).mean()
        self.actor_optimizer.zero_grad(set_to_none=True); actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(),5,error_if_nonfinite=True); self.actor_optimizer.step()
        self.critic.requires_grad_(True)
        with torch.no_grad():
            for online,target_net in [(self.actor,self.target_actor),(self.critic,self.target_critic)]:
                for p,q in zip(online.parameters(),target_net.parameters()):
                    q.lerp_(p,.005)
        self.ddpg_updates += 1
        self.last_losses.update(critic=float(loss.detach()),actor=float(actor_loss.detach()))
