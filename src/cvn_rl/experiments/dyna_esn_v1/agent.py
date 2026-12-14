"""Dyna-ESN core, retaining target-max, fixed reservoirs and paired filtering.

See implementation_plan_20261017.md for all environment/optimizer adaptations.
No simulator object or privileged step_info is accepted by this module.
"""
from __future__ import annotations

import copy
import hashlib
import json
import pickle
import time
from dataclasses import dataclass

import numpy as np

from cvn_rl.simulation.actions import build_action_mask
from cvn_rl.simulation.state_builder import feature_slices


def spectral_project(w, bound):
    norm = float(np.linalg.norm(w, ord=2))
    if norm > bound:
        w *= bound / norm
    return norm > bound


def reservoir_matrix(rng, rows, cols, bound, algorithm3=False):
    w = rng.normal(size=(rows, cols))
    if algorithm3:
        # Algorithm 3: Gaussian -> prescribed scaling -> actual norm check.
        mu = (np.sqrt(rows - .5) + np.sqrt(cols - .5)) ** 2
        scale = np.sqrt(mu) * (1 / np.sqrt(rows - .5) + 1 / np.sqrt(cols - .5)) ** (1 / 3)
        w *= bound / (3 * scale + mu)
        spectral_project(w, bound)
    else:
        w *= bound / max(float(np.linalg.norm(w, ord=2)), 1e-12)
    return w


@dataclass
class Adam:
    """Explicit Adam for linear readouts; tested with a finite-difference loss."""
    m: np.ndarray
    v: np.ndarray
    t: int = 0

    @classmethod
    def zeros(cls, w):
        return cls(np.zeros_like(w), np.zeros_like(w))

    def step(self, w, gradient, lr):
        if not np.all(np.isfinite(gradient)):
            raise FloatingPointError('nonfinite readout gradient')
        self.t += 1
        self.m = .9 * self.m + .1 * gradient
        self.v = .999 * self.v + .001 * gradient ** 2
        w -= lr * (self.m / (1 - .9 ** self.t)) / (np.sqrt(self.v / (1 - .999 ** self.t)) + 1e-8)


class ObservationCodec:
    def __init__(self, m, features, queue_capacity=10, thresholds=None):
        self.m = m
        self.features = list(features)
        self.slices = feature_slices(m, features)
        self.dim = max(s.stop for s in self.slices.values())
        self.root_dim = np.sqrt(self.dim)
        self.queue_capacity = queue_capacity
        self.thresholds = thresholds
        required = {'delta', 'fresh_dqi', 'theta', 'power_cap', 'queue_occupancy', 'vehicle_context'}
        if not required.issubset(self.slices) or any(x in self.slices for x in ['blackout_remaining', 'dwell_remaining']):
            raise ValueError('unsupported observation schema for fixed-duration Dyna')

    def units(self, obs):
        units = np.asarray(obs, dtype=float).copy()
        if not np.all(np.isfinite(units)):
            raise ValueError('observation contains nonfinite values')
        if 'dqi_age' in self.slices:
            s = self.slices['dqi_age']
            age = np.maximum(units[..., s], 0)
            units[..., s] = age / (1 + age)
        return np.clip(units, 0, 1)

    def encode(self, obs):
        return self.units(obs) / self.root_dim

    def project_prediction(self, normalized, current_obs):
        units = np.clip(normalized * self.root_dim, 0, 1)
        for key in ['delta', 'dqi_available', 'prediction_available', 'sensing_available']:
            if key in self.slices:
                s = self.slices[key]
                units[:, s] = (units[:, s] >= .5).astype(float)
        q = self.slices['queue_occupancy']
        units[:, q] = np.rint(units[:, q] * self.queue_capacity) / self.queue_capacity
        # Identity is known and constant, not a privileged predicted quantity.
        s = self.slices['vehicle_context']
        units[:, s] = self.units(current_obs)[:, s]
        if 'hol_age' in self.slices:
            units[units[:, q.start] == 0, self.slices['hol_age']] = 0
        return units / self.root_dim

    def masks(self, encoded):
        units = encoded * self.root_dim
        masks = []
        for row in units:
            mask = build_action_mask(row[self.slices['delta']], row[self.slices['theta']],
                                     row[self.slices['power_cap']], ['action_mask'], self.thresholds)
            if row[self.slices['queue_occupancy']][0] <= 0:
                mask[:] = False
                mask[0] = True
            masks.append(mask)
        return np.stack(masks)


def q_loss_gradient(w, hidden, actions, targets):
    predicted = np.sum(w[actions] * hidden, axis=1)
    error = predicted - targets
    gradient = np.zeros_like(w)
    np.add.at(gradient, actions, 2 / len(actions) * error[:, None] * hidden)
    return float(np.mean(error ** 2)), gradient


def target_max(w, next_hidden, masks, rewards, done, gamma):
    values = next_hidden @ w.T
    maximum = np.max(np.where(masks, values, -np.inf), axis=1)
    if not np.all(np.isfinite(maximum)):
        raise ValueError('bootstrap mask has no valid action')
    return rewards + gamma * (1 - done) * maximum


class DynaESN:
    name = 'dyna_esn_adapted_fixed_duration'

    def __init__(self, m, n, seed, features, settings, thresholds=None):
        self.m, self.n, self.seed = int(m), int(n), int(seed)
        self.settings = dict(settings)
        self.codec = ObservationCodec(m, features, thresholds=thresholds)
        self.rng = np.random.default_rng(seed)
        self.d = self.codec.dim
        self.actions = 1 + 2 * m
        h = int(settings['hidden_size'])
        self.win = reservoir_matrix(self.rng, h, self.d, settings['q_input_norm'], True)
        self.wrec = reservoir_matrix(self.rng, h, h, settings['q_recurrent_norm'], True)
        self.ein = reservoir_matrix(self.rng, h, self.d + self.actions, settings['model_input_norm'])
        self.erec = reservoir_matrix(self.rng, h, h, settings['model_recurrent_norm'])
        self.wq = self.rng.normal(0, .01, (self.actions, h))
        self.we = self.rng.normal(0, .01, (self.d + 1, h))
        spectral_project(self.we, settings['model_output_norm'])
        self.target = self.wq.copy()
        self.q_optimizer = Adam.zeros(self.wq)
        self.e_optimizer = Adam.zeros(self.we)
        self.hq = np.zeros((n, h))
        self.he = np.zeros((n, h))
        self.buffer = []
        self.last = None
        self.eval_mode = False
        self.env_steps = 0
        self.blocks = 0
        self.unique_real_seen = 0
        self.generated = 0
        self.accepted = 0
        self.real_presentations = 0
        self.synthetic_presentations = 0
        self.model_seconds = 0.0
        self.q_seconds = 0.0

    def epsilon(self):
        s = self.settings
        fraction = min(self.env_steps / s['epsilon_decay_slots'], 1)
        return s['epsilon_start'] + fraction * (s['epsilon_end'] - s['epsilon_start'])

    def reset_episode(self):
        self.hq.fill(0)
        self.he.fill(0)
        self.last = None

    def select_actions(self, obs, infos):
        if obs.shape != (self.n, self.d):
            raise ValueError('VT count/observation shape mismatch')
        encoded = self.codec.encode(obs)
        self.hq = np.tanh(encoded @ self.win.T + self.hq @ self.wrec.T)
        masks = np.stack([i['action_mask'] for i in infos])
        values = self.hq @ self.wq.T
        selected = np.argmax(np.where(masks, values, -np.inf), axis=1)
        if not self.eval_mode:
            for i in np.flatnonzero(self.rng.random(self.n) < self.epsilon()):
                selected[i] = self.rng.choice(np.flatnonzero(masks[i]))
            self.last = (encoded.copy(), self.hq.copy(), np.asarray(obs).copy())
        return selected

    def observe(self, actions, rewards, next_obs, done, next_infos):
        if self.eval_mode:
            return
        if self.last is None:
            raise RuntimeError('observe called without its own real select_actions')
        encoded, hidden, current_obs = self.last
        one_hot = np.eye(self.actions)[actions]
        self.he = np.tanh(np.concatenate([encoded, one_hot], axis=1) @ self.ein.T + self.he @ self.erec.T)
        next_encoded = self.codec.encode(next_obs)
        next_hidden = np.tanh(next_encoded @ self.win.T + hidden @ self.wrec.T)
        self.buffer.append(dict(hidden=hidden, model_hidden=self.he.copy(), current_obs=current_obs,
                                next_encoded=next_encoded, next_hidden=next_hidden,
                                next_mask=np.stack([i['action_mask'] for i in next_infos]),
                                actions=np.asarray(actions).copy(), rewards=np.asarray(rewards) / self.settings['reward_scale'],
                                done=np.full(self.n, float(done))))
        self.env_steps += 1
        self.unique_real_seen += self.n
        self.last = None

    def train_block(self):
        if not self.buffer or self.eval_mode:
            raise ValueError('empty/evaluation training block')
        data = {k: np.concatenate([r[k] for r in self.buffer]) for k in self.buffer[0]}
        count = len(data['actions'])
        # No online learning occurs during collection, so this equals block-start sync.
        self.target = self.wq.copy()
        s = self.settings
        labels = np.column_stack([data['next_encoded'], data['rewards']])
        accepted_count = 0
        errors = np.array([])
        model_loss = 0.0
        projections = 0
        q_loss = 0.0
        for epoch in range(int(s['epochs'])):
            accepted = np.zeros(count, dtype=bool)
            predicted = None
            if s['use_model_samples']:
                started = time.perf_counter()
                # Cache BEFORE any model update in this epoch (Algorithm 1).
                raw_prediction = data['model_hidden'] @ self.we.T
                predicted = raw_prediction.copy()
                predicted[:, :self.d] = self.codec.project_prediction(raw_prediction[:, :self.d], data['current_obs'])
                predicted[:, self.d] = np.clip(predicted[:, self.d], -1, 1)
                errors = np.linalg.norm(predicted - labels, axis=1)
                accepted = errors <= s['tau']
                self.generated += count
                accepted_count += int(accepted.sum())
                for batch in np.array_split(self.rng.permutation(count), max(1, int(np.ceil(count / s['batch_size'])))):
                    error = data['model_hidden'][batch] @ self.we.T - labels[batch]
                    gradient = 2 / len(batch) * error.T @ data['model_hidden'][batch]
                    model_loss = float(np.mean(np.sum(error ** 2, axis=1)))
                    self.e_optimizer.step(self.we, gradient, s['learning_rate'])
                projections += spectral_project(self.we, s['model_output_norm'])
                self.model_seconds += time.perf_counter() - started
            started = time.perf_counter()
            real_targets = target_max(self.target, data['next_hidden'], data['next_mask'],
                                      data['rewards'], data['done'], s['gamma'])
            states, actions, targets = data['hidden'], data['actions'], real_targets
            if accepted.any():
                next_prediction = predicted[accepted, :self.d]
                synthetic_hidden = np.tanh(next_prediction @ self.win.T + data['hidden'][accepted] @ self.wrec.T)
                synthetic_targets = target_max(self.target, synthetic_hidden, self.codec.masks(next_prediction),
                                               predicted[accepted, self.d], data['done'][accepted], s['gamma'])
                states = np.concatenate([states, data['hidden'][accepted]])
                actions = np.concatenate([actions, data['actions'][accepted]])
                targets = np.concatenate([targets, synthetic_targets])
                self.synthetic_presentations += int(accepted.sum())
            self.real_presentations += count
            for batch in np.array_split(self.rng.permutation(len(actions)), max(1, int(np.ceil(len(actions) / s['batch_size'])))):
                q_loss, gradient = q_loss_gradient(self.wq, states[batch], actions[batch], targets[batch])
                self.q_optimizer.step(self.wq, gradient, s['learning_rate'])
            projections += spectral_project(self.wq, s['q_output_norm'])
            self.q_seconds += time.perf_counter() - started
        self.accepted += accepted_count
        self.blocks += 1
        self.buffer.clear()
        return dict(block=self.blocks, joint_slots=self.env_steps, unique_real_transitions=self.unique_real_seen,
                    real_transitions_in_block=count, model_generated_in_block=count * s['epochs'] if s['use_model_samples'] else 0,
                    accepted_in_block=accepted_count, accepted_fraction=accepted_count / max(count * s['epochs'], 1),
                    model_generated_total=self.generated, model_accepted_total=self.accepted,
                    real_presentations=self.real_presentations, synthetic_presentations=self.synthetic_presentations,
                    duration_augmentation_samples=0, model_loss_last=model_loss, q_loss_last=q_loss,
                    model_error_l2_mean_last=float(np.mean(errors)) if errors.size else None,
                    model_error_l2_p95_last=float(np.quantile(errors, .95)) if errors.size else None,
                    model_gradient_updates=self.e_optimizer.t, q_gradient_updates=self.q_optimizer.t,
                    output_projections=projections, model_training_seconds=self.model_seconds,
                    q_training_seconds=self.q_seconds, parameter_hash=self.parameter_hash())

    def parameter_hash(self):
        h = hashlib.sha256()
        for w in [self.win, self.wrec, self.ein, self.erec, self.wq, self.we, self.target]:
            h.update(np.ascontiguousarray(w).tobytes())
        return h.hexdigest()

    def snapshot(self):
        return pickle.dumps(self, protocol=5)

    def runtime_hash(self):
        # Pickle bytes can change memoization/layout after a round-trip. Compare
        # values, including optimizer/RNG/replay/hidden state, not serialization.
        def canonical(value):
            if isinstance(value, np.random.Generator):
                return canonical(value.bit_generator.state)
            if isinstance(value, np.ndarray):
                return dict(array_sha=hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest(),
                            dtype=str(value.dtype), shape=list(value.shape))
            if isinstance(value, np.generic):
                return value.item()
            if isinstance(value, dict):
                return {str(k): canonical(v) for k, v in sorted(value.items(), key=lambda p: str(p[0]))}
            if isinstance(value, (list, tuple)):
                return [canonical(v) for v in value]
            if isinstance(value, slice):
                return [value.start, value.stop, value.step]
            if hasattr(value, '__dict__'):
                return canonical(vars(value))
            return value
        return hashlib.sha256(json.dumps(canonical(vars(self)), sort_keys=True, allow_nan=False).encode()).hexdigest()

    def restore(self, snapshot):
        restored = pickle.loads(snapshot)
        self.__dict__.clear()
        self.__dict__.update(restored.__dict__)

    def clone(self):
        return copy.deepcopy(self)

    def parameters(self):
        return dict(q_trainable=int(self.wq.size), model_trainable=int(self.we.size),
                    q_fixed=int(self.win.size + self.wrec.size), model_fixed=int(self.ein.size + self.erec.size),
                    target_stored=int(self.target.size), backend='numpy_cpu_float64', vram_peak_mib=None)
