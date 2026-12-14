"""Locked Dyna B mechanisms with the registered 77+OL-permission interface."""
import time
import numpy as np

from cvn_rl.experiments.dyna_esn_v1.agent import (
    ObservationCodec, DynaESN, Adam, reservoir_matrix, spectral_project,
    target_max, q_loss_gradient,
)
from cvn_rl.experiments.dyna_esn_v2.agent import ControlledDynaESN
from cvn_rl.experiments.r5c2_v2.environment import STATE
from cvn_rl.simulation.state_builder import feature_slices
from cvn_rl.experiments.vt_pu_service_training_v1.environment import service_admission


class MobilityCodec(ObservationCodec):
    def __init__(self):
        self.m, self.dim = 10, 77
        self.features = list(STATE)
        self.slices = feature_slices(10, STATE)
        self.root_dim = np.sqrt(77.)
        self.queue_capacity = 10
        self.scaling = 'sqrt_d'
        self.thresholds = None

    def canonical(self, encoded):
        return encoded

    def project_prediction(self, normalized, current_obs):
        u = np.clip(np.asarray(normalized) * self.root_dim, 0, 1)
        u[:, 40:42] = 0
        u[:, 42:43] = np.rint(u[:, 42:43] * 10) / 10
        u[:, 54:55] = self.units(current_obs)[:, 54:55]
        u[:, 55:56] = u[:, 55:56] >= .5
        u[:, 56:57] = 1
        block = u[:, 30:40].copy()
        u[:, 30:40] = 0
        valid = block.max(axis=1) >= .5
        rows = np.flatnonzero(valid)
        u[rows, 30 + block[rows].argmax(axis=1)] = 1
        u[u[:, 42] == 0, 43] = 0
        return u / self.root_dim

    def project_aux(self, raw):
        return (np.clip(raw * self.root_dim, 0, 1) >= .5).astype(float) / self.root_dim

    def masks_from_units(self, units, ol_bits):
        # Same UL service arithmetic/threshold as ServiceEnv, no future trace.
        units = np.asarray(units)
        caps = units[:, 57:67]  # Pmax=1mW, ceiling=1 in this contract.
        passed, _ = service_admission(units, caps, np.resize([5., 10., 20.], 10),
                                      49.74780576532864, 1., 1., 3200.)
        masks = np.ones((len(units), 21), bool)
        masks[:, 1::2] = (units[:, 10:20] > .5) & np.asarray(ol_bits, bool)
        masks[:, 2::2] = passed
        masks[:, 1:] &= units[:, 42:43] > 0
        return masks

    def masks(self, encoded, aux):
        return self.masks_from_units(encoded * self.root_dim, aux * self.root_dim >= .5)


class MobilityDyna(ControlledDynaESN):
    name = 'dyna_esn_B_mobility77'

    def __init__(self, seed, settings):
        # Preserve original draw order; avoid the legacy constructor's schema.
        self.m, self.n, self.seed, self.d, self.actions = 10, 10, int(seed), 77, 21
        self.settings = dict(settings)
        if settings['semantic_guard'] or settings['project_readouts'] or settings['observation_scaling'] != 'sqrt_d':
            raise ValueError('unregistered Dyna B configuration')
        self.codec = MobilityCodec()
        self.rng = np.random.default_rng(seed)
        h = int(settings['hidden_size'])
        self.win = reservoir_matrix(self.rng, h, 77, settings['q_input_norm'], True)
        self.wrec = reservoir_matrix(self.rng, h, h, settings['q_recurrent_norm'], True)
        self.ein = reservoir_matrix(self.rng, h, 98, settings['model_input_norm'])
        self.erec = reservoir_matrix(self.rng, h, h, settings['model_recurrent_norm'])
        self.wq = self.rng.normal(0, .01, (21, h))
        self.we = self.rng.normal(0, .01, (88, h))
        spectral_project(self.we, settings['model_output_norm'])
        self.target = self.wq.copy()
        self.q_optimizer, self.e_optimizer = Adam.zeros(self.wq), Adam.zeros(self.we)
        self.hq, self.he = np.zeros((10, h)), np.zeros((10, h))
        self.buffer, self.last = [], None
        self.eval_mode = False
        self.env_steps = self.blocks = self.unique_real_seen = 0
        self.generated = self.accepted = self.real_presentations = self.synthetic_presentations = 0
        self.model_seconds = self.q_seconds = 0.
        self.last_block_diagnostics = None

    def observe(self, actions, rewards, next_obs, done, next_infos):
        DynaESN.observe(self, actions, rewards, next_obs, done, next_infos)
        if not self.eval_mode:
            self.buffer[-1]['next_ol_aux'] = np.stack([i['action_mask'][1::2] for i in next_infos]) / self.codec.root_dim

    def classify(self, prediction, labels, true_next_masks):
        errors = np.linalg.norm(prediction[:, :78] - labels[:, :78], axis=1)
        masks = self.codec.masks(prediction[:, :77], prediction[:, 78:88])
        numerical = errors <= self.settings['tau']
        semantic = np.all(masks == true_next_masks, axis=1)
        return errors, numerical, semantic, numerical.copy(), masks

    def generated_targets(self, predicted, hidden, done):
        masks = self.codec.masks(predicted[:, :77], predicted[:, 78:88])
        branch = np.tanh(predicted[:, :77] @ self.win.T + hidden @ self.wrec.T)
        return target_max(self.target, branch, masks, predicted[:, 77], done, self.settings['gamma'])

    def train_block(self):
        if self.eval_mode or not self.buffer:
            raise ValueError('empty/eval Dyna block')
        data = {k: np.concatenate([r[k] for r in self.buffer]) for k in self.buffer[0]}
        count, s = len(data['actions']), self.settings
        self.target = self.wq.copy()
        labels = np.column_stack([data['next_encoded'], data['rewards'], data['next_ol_aux']])
        real = target_max(self.target, data['next_hidden'], data['next_mask'], data['rewards'], data['done'], s['gamma'])
        tally = dict(accepted=0, semantic=0, accepted_mask_wrong=0, accepted_collapsed=0)
        errors = np.zeros(count)
        model_loss = q_loss = 0.
        for _ in range(s['epochs']):
            started = time.perf_counter()
            raw = data['model_hidden'] @ self.we.T
            if not np.isfinite(raw).all():
                raise FloatingPointError('nonfinite Dyna prediction')
            pred = raw.copy()
            pred[:, :77] = self.codec.project_prediction(raw[:, :77], data['current_obs'])
            pred[:, 77] = np.clip(raw[:, 77], -1, 1)
            pred[:, 78:88] = self.codec.project_aux(raw[:, 78:88])
            errors, numerical, semantic, accepted, masks = self.classify(pred, labels, data['next_mask'])
            self.generated += count
            tally['accepted'] += int(accepted.sum())
            tally['semantic'] += int(semantic.sum())
            tally['accepted_mask_wrong'] += int((accepted & ~semantic).sum())
            tally['accepted_collapsed'] += int((accepted & ~masks[:, 1:].any(1) & data['next_mask'][:, 1:].any(1)).sum())
            for batch in np.array_split(self.rng.permutation(count), math_batches(count, s['batch_size'])):
                error = data['model_hidden'][batch] @ self.we.T - labels[batch]
                self.e_optimizer.step(self.we, 2 / len(batch) * error.T @ data['model_hidden'][batch], s['learning_rate'])
                model_loss = float(np.mean(np.sum(error ** 2, axis=1)))
            self.model_seconds += time.perf_counter() - started
            started = time.perf_counter()
            states, actions, targets = data['hidden'], data['actions'], real
            if accepted.any():
                generated = self.generated_targets(pred[accepted], data['hidden'][accepted], data['done'][accepted])
                states = np.concatenate([states, data['hidden'][accepted]])
                actions = np.concatenate([actions, data['actions'][accepted]])
                targets = np.concatenate([targets, generated])
                self.synthetic_presentations += int(accepted.sum())
            self.real_presentations += count
            for batch in np.array_split(self.rng.permutation(len(actions)), math_batches(len(actions), s['batch_size'])):
                q_loss, gradient = q_loss_gradient(self.wq, states[batch], actions[batch], targets[batch])
                self.q_optimizer.step(self.wq, gradient, s['learning_rate'])
            self.q_seconds += time.perf_counter() - started
            if not np.isfinite(self.wq).all() or not np.isfinite(self.we).all():
                raise FloatingPointError('nonfinite Dyna readout')
        self.accepted += tally['accepted']
        self.blocks += 1
        self.buffer.clear()
        self.last_block_diagnostics = dict(block=self.blocks, joint_slots=self.env_steps,
            unique_real_transitions=self.unique_real_seen, real_transitions_in_block=count,
            model_generated_in_block=count*s['epochs'], model_generated_total=self.generated,
            model_accepted_total=self.accepted, real_presentations=self.real_presentations,
            synthetic_presentations=self.synthetic_presentations, model_gradient_updates=self.e_optimizer.t,
            q_gradient_updates=self.q_optimizer.t, output_projections=0, duration_augmentation_samples=0,
            model_error_canonical_mean_last=float(errors.mean()), model_loss_last=model_loss,
            q_loss_last=q_loss, model_training_seconds=self.model_seconds, q_training_seconds=self.q_seconds,
            parameter_hash=self.parameter_hash(), fixed_reservoir_hash=self.fixed_hash(), **tally)
        return self.last_block_diagnostics


def math_batches(count, size):
    return max(1, int(np.ceil(count / size)))
