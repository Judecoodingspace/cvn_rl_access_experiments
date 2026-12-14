"""Four prespecified adaptation controls. No simulator/privileged labels here."""
from __future__ import annotations

import hashlib
import time

import numpy as np

from cvn_rl.experiments.dyna_esn_v1.agent import (
    DynaESN, ObservationCodec, q_loss_gradient, spectral_project, target_max,
)
from cvn_rl.simulation.actions import DEFAULT_ACTION_MASK_THRESHOLDS


class ControlCodec(ObservationCodec):
    def __init__(self, *args, scaling='sqrt_d', **kwargs):
        super().__init__(*args, **kwargs)
        if scaling not in ('sqrt_d', 'units'):
            raise ValueError('unregistered observation scaling')
        self.scaling = scaling

    def encode(self, obs):
        return super().encode(obs) if self.scaling == 'sqrt_d' else self.units(obs)

    def project_prediction(self, encoded, current_obs):
        if self.scaling == 'sqrt_d':
            return super().project_prediction(encoded, current_obs)
        return super().project_prediction(encoded / self.root_dim, current_obs) * self.root_dim

    def canonical(self, encoded):
        return encoded if self.scaling == 'sqrt_d' else encoded / self.root_dim

    def masks(self, encoded):
        # Vectorized equivalent of v1's build_action_mask for this fixed schema.
        # Boundary/null-threshold parity is tested against the original helper.
        units = encoded * self.root_dim if self.scaling == 'sqrt_d' else encoded
        thresholds = {**DEFAULT_ACTION_MASK_THRESHOLDS, **dict(self.thresholds or {})}
        if any(thresholds[k] is None for k in ('sensing_idle_min', 'underlay_power_cap_min')):
            raise ValueError('required action threshold is null')
        masks = np.ones((len(units), 1 + 2 * self.m), dtype=bool)
        masks[:, 1::2] = units[:, self.slices['delta']] > thresholds['sensing_idle_min']
        if thresholds['overlay_theta_min'] is not None:
            masks[:, 1::2] &= units[:, self.slices['theta']] > thresholds['overlay_theta_min']
        masks[:, 2::2] = units[:, self.slices['power_cap']] > thresholds['underlay_power_cap_min']
        if thresholds['underlay_theta_min'] is not None:
            masks[:, 2::2] &= units[:, self.slices['theta']] > thresholds['underlay_theta_min']
        masks[:, 1:] &= units[:, self.slices['queue_occupancy']] > 0
        return masks


class ControlledDynaESN(DynaESN):
    name = 'dyna_esn_fixed_duration_v2_control'

    def __init__(self, m, n, seed, features, settings, thresholds=None):
        super().__init__(m, n, seed, features, settings, thresholds)
        # No random draws or weight changes: all variants start identically.
        self.codec = ControlCodec(m, features, thresholds=thresholds,
                                  scaling=settings['observation_scaling'])
        self.last_block_diagnostics = None

    def fixed_hash(self):
        h = hashlib.sha256()
        for w in (self.win, self.wrec, self.ein, self.erec):
            h.update(np.ascontiguousarray(w).tobytes())
        return h.hexdigest()

    def classify(self, prediction, labels, true_next_masks):
        residual = prediction - labels
        if self.codec.scaling == 'units':
            residual = residual.copy()
            residual[:, :self.d] /= self.codec.root_dim
        errors = np.linalg.norm(residual, axis=1)
        predicted_masks = self.codec.masks(prediction[:, :self.d])
        numerical = errors <= self.settings['tau']
        semantic = np.all(predicted_masks == true_next_masks, axis=1)
        accepted = numerical & semantic if self.settings['semantic_guard'] else numerical
        return errors, numerical, semantic, accepted, predicted_masks

    def train_block(self):
        if not self.buffer or self.eval_mode:
            raise ValueError('empty/evaluation training block')
        data = {k: np.concatenate([r[k] for r in self.buffer]) for k in self.buffer[0]}
        count = len(data['actions'])
        self.target = self.wq.copy()
        s = self.settings
        labels = np.column_stack([data['next_encoded'], data['rewards']])
        real_targets = target_max(self.target, data['next_hidden'], data['next_mask'],
                                  data['rewards'], data['done'], s['gamma'])
        tally = dict(numerical=0, semantic=0, accepted=0, numerical_mask_wrong=0,
                     numerical_feasible=0, numerical_collapsed=0, accepted_mask_wrong=0,
                     accepted_feasible=0, accepted_collapsed=0)
        q_projections = model_projections = 0
        model_loss = q_loss = 0.
        errors = np.array([])
        feasible = data['next_mask'][:, 1:].any(axis=1)
        for _ in range(int(s['epochs'])):
            accepted = np.zeros(count, dtype=bool)
            predicted = predicted_masks = None
            if s['use_model_samples']:
                started = time.perf_counter()
                # Predictions cached BEFORE this epoch's model updates.
                raw = data['model_hidden'] @ self.we.T
                if not np.all(np.isfinite(raw)):
                    raise FloatingPointError('nonfinite environment prediction')
                predicted = raw.copy()
                predicted[:, :self.d] = self.codec.project_prediction(raw[:, :self.d], data['current_obs'])
                predicted[:, self.d] = np.clip(raw[:, self.d], -1, 1)
                errors, numerical, semantic, accepted, predicted_masks = self.classify(predicted, labels, data['next_mask'])
                collapsed = ~predicted_masks[:, 1:].any(axis=1)
                for key, values in dict(numerical=numerical, semantic=semantic, accepted=accepted,
                    numerical_mask_wrong=numerical & ~semantic,
                    numerical_feasible=numerical & feasible,
                    numerical_collapsed=numerical & feasible & collapsed,
                    accepted_mask_wrong=accepted & ~semantic,
                    accepted_feasible=accepted & feasible,
                    accepted_collapsed=accepted & feasible & collapsed).items():
                    tally[key] += int(values.sum())
                self.generated += count
                for batch in np.array_split(self.rng.permutation(count), max(1, int(np.ceil(count / s['batch_size'])))):
                    error = data['model_hidden'][batch] @ self.we.T - labels[batch]
                    gradient = 2 / len(batch) * error.T @ data['model_hidden'][batch]
                    model_loss = float(np.mean(np.sum(error ** 2, axis=1)))
                    self.e_optimizer.step(self.we, gradient, s['learning_rate'])
                if s['project_readouts']:
                    model_projections += spectral_project(self.we, s['model_output_norm'])
                self.model_seconds += time.perf_counter() - started
            started = time.perf_counter()
            states, actions, targets = data['hidden'], data['actions'], real_targets
            if accepted.any():
                next_prediction = predicted[accepted, :self.d]
                synthetic_hidden = np.tanh(next_prediction @ self.win.T + data['hidden'][accepted] @ self.wrec.T)
                # Never substitute true_next_masks in the generated TD target.
                synthetic_targets = target_max(self.target, synthetic_hidden, predicted_masks[accepted],
                                               predicted[accepted, self.d], data['done'][accepted], s['gamma'])
                states = np.concatenate([states, data['hidden'][accepted]])
                actions = np.concatenate([actions, data['actions'][accepted]])
                targets = np.concatenate([targets, synthetic_targets])
                self.synthetic_presentations += int(accepted.sum())
            self.real_presentations += count
            for batch in np.array_split(self.rng.permutation(len(actions)), max(1, int(np.ceil(len(actions) / s['batch_size'])))):
                q_loss, gradient = q_loss_gradient(self.wq, states[batch], actions[batch], targets[batch])
                self.q_optimizer.step(self.wq, gradient, s['learning_rate'])
            if s['project_readouts']:
                q_projections += spectral_project(self.wq, s['q_output_norm'])
            self.q_seconds += time.perf_counter() - started
            if any(not np.all(np.isfinite(w)) for w in (self.wq, self.we)):
                raise FloatingPointError('nonfinite readout; no replacement clipping is allowed')
        self.accepted += tally['accepted']
        self.blocks += 1
        self.buffer.clear()
        generated = count * int(s['epochs']) if s['use_model_samples'] else 0
        q_norm, model_norm = (float(np.linalg.norm(w, 2)) for w in (self.wq, self.we))
        hidden_norm = np.linalg.norm(data['hidden'], axis=1)
        model_hidden_norm = np.linalg.norm(data['model_hidden'], axis=1)
        labels_norm = np.linalg.norm(labels, axis=1)
        result = dict(block=self.blocks, joint_slots=self.env_steps, unique_real_transitions=self.unique_real_seen,
            real_transitions_in_block=count, model_generated_in_block=generated,
            accepted_in_block=tally['accepted'], model_generated_total=self.generated, model_accepted_total=self.accepted,
            real_presentations=self.real_presentations, synthetic_presentations=self.synthetic_presentations,
            duration_augmentation_samples=0, q_output_norm=q_norm, model_output_norm=model_norm,
            q_output_projections=q_projections, model_output_projections=model_projections,
            output_projections=q_projections + model_projections,
            q_target_outside_old_cap_fraction=float(np.mean(np.abs(real_targets) > s['q_output_norm'] * hidden_norm + 1e-12)),
            q_target_outside_current_norm_fraction=float(np.mean(np.abs(real_targets) > q_norm * hidden_norm + 1e-12)),
            model_target_outside_old_cap_fraction=float(np.mean(labels_norm > s['model_output_norm'] * model_hidden_norm + 1e-12)),
            model_target_outside_current_norm_fraction=float(np.mean(labels_norm > model_norm * model_hidden_norm + 1e-12)),
            real_td_abs_error_end=float(np.mean(np.abs(np.sum(self.wq[data['actions']] * data['hidden'], axis=1) - real_targets))),
            model_raw_l2_error_end=float(np.mean(np.linalg.norm(data['model_hidden'] @ self.we.T - labels, axis=1))),
            model_error_canonical_mean_last=float(np.mean(errors)) if errors.size else None,
            model_error_canonical_p95_last=float(np.quantile(errors, .95)) if errors.size else None,
            model_loss_last=model_loss, q_loss_last=q_loss,
            model_gradient_updates=self.e_optimizer.t, q_gradient_updates=self.q_optimizer.t,
            model_training_seconds=self.model_seconds, q_training_seconds=self.q_seconds,
            parameter_hash=self.parameter_hash(), fixed_reservoir_hash=self.fixed_hash(),
            **{k + '_count': v for k, v in tally.items()})
        for label, num, den in (
            ('numerical_acceptance_fraction', tally['numerical'], generated),
            ('semantic_match_fraction', tally['semantic'], generated),
            ('accepted_fraction', tally['accepted'], generated),
            ('numerical_mask_disagreement_fraction', tally['numerical_mask_wrong'], tally['numerical']),
            ('numerical_mask_collapse_fraction', tally['numerical_collapsed'], tally['numerical_feasible']),
            ('accepted_mask_disagreement_fraction', tally['accepted_mask_wrong'], tally['accepted']),
            ('accepted_mask_collapse_fraction', tally['accepted_collapsed'], tally['accepted_feasible'])):
            result[label] = num / den if den else None
        self.last_block_diagnostics = result
        return result
