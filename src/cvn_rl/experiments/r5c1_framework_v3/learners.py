"""Registered short-budget recipes; original Q/DDQN/DDPG update cores retained."""
from dataclasses import replace
import numpy as np
import torch
from ..r5c1_framework_v1.proposed import ProposedLearner as BaseProposed
from ..r5c1_framework_v1.har_ddpg import HARLearner as BaseHAR
from ..r5c1_framework_v1.engine import Agents as BaseAgents
from ..r5c1_framework_v1.induced import InducedLearner
from ..r5c1_framework_v1.schemas import ActionProposal
from ..r5c1_framework_v2_candidate.protection import deterministic_ul_power


def piecewise(clock, knots):
    return float(np.interp(clock, np.array(knots)[:, 0], np.array(knots)[:, 1]))


class ProposedLearner(BaseProposed):
    def __init__(self, root, row, recipe):
        super().__init__(root, row)
        self.recipe = recipe
        for group in self.core.optimizer.param_groups:
            group['lr'] = recipe['proposed_shared']['lr']
        self.core.gamma = recipe['proposed_shared']['gamma']
        self.core.learning_rate = recipe['proposed_shared']['lr']

    def select(self, context):
        with torch.no_grad():
            q = self.core.q_net(torch.tensor(context.observation.copy())[None])[0].numpy()
        q[~context.mask] = -np.inf
        epsilon = piecewise(context.global_controlled, self.recipe['proposed_shared']['epsilon_knots'])
        explore = not self.eval_mode and self.rng.random() < epsilon
        action = int(self.rng.choice(np.flatnonzero(context.mask))) if explore else int(q.argmax())
        channel = (action-1)//2 if action else -1
        if channel < 0:
            power = 0.
        elif self.row == 'A2':
            power = 1.
        else:
            power = float(deterministic_ul_power(context.cap_mw[channel], context.observation[10+channel],
                                                self.recipe['B2']['UL_eta']))
        return ActionProposal(channel, power, action)

    def learn(self, controlled):
        if self.eval_mode or controlled <= self.last_clock:
            return
        self.last_clock = controlled; self.core.env_steps = controlled
        p = self.recipe['proposed_shared']
        if controlled >= p['warmup_controlled'] and len(self.core.replay) >= 128 and controlled % p['update_every'] == 0:
            self.core._update_network(); self.updates += 1
            with torch.no_grad():
                for target, online in zip(self.core.target_net.parameters(), self.core.q_net.parameters()):
                    target.lerp_(online, p['target_soft_tau_per_update'])


class HARLearner(BaseHAR):
    def __init__(self, root, vehicle, recipe):
        super().__init__(root, vehicle)
        self.recipe = recipe['B1']
        for group in self.actor_optimizer.param_groups: group['lr'] = self.recipe['actor_lr']
        for group in self.critic_optimizer.param_groups: group['lr'] = self.recipe['critic_lr']

    def select(self, context):
        warm = context.global_controlled < 5000 if not self.eval_mode else self.behavior_phase < 5000
        legal = np.flatnonzero(context.local_mask)
        if warm:
            action = int(self.rng.choice(legal))
            fraction = float(self.rng.uniform()) if action else 0.
            return ActionProposal(action-1, fraction*float(context.cap_mw[action-1]) if action else 0., action)
        state = torch.tensor(context.observation.copy())[None]
        with torch.no_grad():
            latent = self.actor(state)[0].numpy()
            if not self.eval_mode:
                sd = piecewise(context.global_controlled, self.recipe['noise_SD_knots'])
                latent = np.clip(latent+self.rng.normal(0, sd, 8), -1, 1).astype(np.float32)
            z = torch.tensor(latent)
            action = self.har.nearest(z[:6], legal)
            fraction = float(self.har.decode(state, torch.tensor([action]), z[6:][None])[0]) if action else 0.
        return ActionProposal(action-1, fraction*float(context.cap_mw[action-1]) if action else 0., action, latent.copy())

    @staticmethod
    def fraction_transition(tr):
        action = tr.proposal.action
        cap = float(tr.context.cap_mw[action-1]) if action else 0.
        fraction = tr.proposal.power_mw/cap if action else 0.
        if not -1e-7 <= fraction <= 1+1e-7:
            raise ValueError('HAR requested power is not a feasible cap fraction')
        # Only the raw representation-training copy stores the normalized reconstruction target.
        # The critic keeps the original behaviour latent and actual requested mW transition.
        return replace(tr, proposal=replace(tr.proposal, power_mw=float(np.clip(fraction, 0, 1))))

    def observe(self, tr):
        if self.eval_mode:
            return
        self.raw.append(self.fraction_transition(tr))
        if tr.proposal.latent is not None:
            self.replay.append(tr)


class Agents(BaseAgents):
    def __init__(self, row, root, recipe):
        self.row = row; self.root = root; self.eval_mode = False
        self.members = ([InducedLearner(root, v) for v in range(10)] if row == 'A1' else
                        [HARLearner(root, v, recipe) for v in range(10)] if row == 'B1' else
                        [ProposedLearner(root, row, recipe)])
