"""Thin adapters; existing Dyna B and reference learning rules are unchanged."""
from __future__ import annotations

import copy
import hashlib
import json
from collections import deque

import numpy as np
import torch

from cvn_rl.agents.shared_multi import create_shared_agent
from cvn_rl.experiments.dyna_esn_v2.agent import ControlledDynaESN


def value_hash(value):
    digest = hashlib.sha256()

    def visit(x):
        if isinstance(x, torch.Tensor):
            visit(x.detach().cpu().numpy())
        elif isinstance(x, np.ndarray):
            digest.update(str((x.dtype, x.shape)).encode())
            digest.update(np.ascontiguousarray(x).tobytes())
        elif isinstance(x, np.random.Generator):
            visit(x.bit_generator.state)
        elif isinstance(x, dict):
            for key in sorted(x, key=str):
                visit(str(key))
                visit(x[key])
        elif isinstance(x, (tuple, list, deque)):
            digest.update(str(len(x)).encode())
            for item in x:
                visit(item)
        elif hasattr(x, '__dict__'):
            visit(vars(x))
        else:
            digest.update(repr(x).encode())
            digest.update(b'\0')
    visit(value)
    return digest.hexdigest()


class Controller:
    def __init__(self, method, env, seed, settings):
        self.method, self.seed = method, int(seed)
        self.n, self.m = env.trace.num_vehicles, env.trace.num_channels
        self.last = None
        if method == 'dyna_esn_B':
            self.policy = ControlledDynaESN(self.m, self.n, seed, env.state_features,
                                            settings, env.action_mask_thresholds)
        elif method in ('proposed_esn_ddqn', 'ddqn_no_esn'):
            self.policy = create_shared_agent(method, self.m, self.n, seed)
            self.policy._ensure_initialized(env._observations())
            if str(self.policy.device) != 'cpu':
                raise ValueError('v4 requires CPU references')
        else:
            raise ValueError('unregistered method')
        self.torch_rng = torch.get_rng_state().clone()

    @property
    def is_dyna(self):
        return self.method == 'dyna_esn_B'

    @property
    def env_steps(self):
        return self.policy.env_steps

    @property
    def eval_mode(self):
        return self.policy.eval_mode

    @eval_mode.setter
    def eval_mode(self, value):
        self.policy.eval_mode = bool(value)

    def reset_episode(self):
        self.policy.reset_episode()
        self.last = None

    def select_actions(self, obs, infos):
        actions = self.policy.select_actions(obs, infos)
        if not self.eval_mode:
            self.last = (obs, infos)
        return actions

    def observe(self, actions, rewards, obs, done, infos):
        if self.eval_mode:
            raise AssertionError('feedback is forbidden during frozen evaluation')
        if self.last is None:
            raise AssertionError('feedback lacks own-vehicle action prefix')
        if self.is_dyna:
            self.policy.observe(actions, rewards, obs, done, infos)
        else:
            old_obs, old_infos = self.last
            torch.set_rng_state(self.torch_rng)
            self.policy.observe_batch(old_obs, actions, rewards, obs, done, old_infos, infos)
            self.torch_rng = torch.get_rng_state().clone()
        self.last = None

    def train_block(self):
        if self.is_dyna:
            return self.policy.train_block()
        p = self.policy
        steps = [int(x['step'].item()) for x in p.optimizer.state.values() if 'step' in x]
        return dict(joint_slots=p.env_steps, unique_real_transitions=p.env_steps * self.n,
                    q_gradient_updates=max(steps, default=0), model_gradient_updates=0,
                    model_generated_total=0, model_accepted_total=0, synthetic_presentations=0,
                    duration_augmentation_samples=0, replay_size=len(p.replay))

    def parameter_hash(self):
        if self.is_dyna:
            return self.policy.parameter_hash()
        p = self.policy
        return value_hash(dict(online=p.q_net.state_dict(), target=p.target_net.state_dict(),
                               win=p.win, wrec=p.wres))

    def runtime_hash(self):
        if self.is_dyna:
            return value_hash(dict(policy=self.policy.runtime_hash(), last=self.last, torch=self.torch_rng))
        p = self.policy
        return value_hash(dict(parameters=self.parameter_hash(), optimizer=p.optimizer.state_dict(),
            replay=p.replay.data, runtime=p.snapshot_runtime_state(), env_steps=p.env_steps,
            last=self.last, torch=self.torch_rng))

    def snapshot_runtime(self):
        if self.is_dyna:
            state = self.policy.snapshot()
        else:
            state = self.policy.snapshot_runtime_state()
        return state, copy.deepcopy(self.last), self.torch_rng.clone()

    def restore_runtime(self, snapshot):
        state, self.last, self.torch_rng = snapshot
        if self.is_dyna:
            self.policy.restore(state)
        else:
            self.policy.restore_runtime_state(state)

    def description(self):
        if self.is_dyna:
            return dict(method=self.method, backend='numpy_cpu_float64',
                        **{k:v for k,v in self.policy.parameters().items() if k != 'backend'})
        p = self.policy
        return dict(method=self.method, backend='pytorch_cpu_float32',
            q_trainable=sum(x.numel() for x in p.q_net.parameters()), model_trainable=0,
            q_fixed=0 if not p.esn else int(p.win.size + p.wres.size),
            target_stored=sum(x.numel() for x in p.target_net.parameters()), vram_peak_mib=None,
            gamma=p.gamma, learning_rate=p.learning_rate, training_batch_size=p.batch_size,
            update_every=p.update_every, target_update_every=p.target_update_every,
            replay_capacity=p.replay.capacity)
