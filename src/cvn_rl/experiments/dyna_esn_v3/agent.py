"""One exogenous collector/model, three readouts with precisely paired batches."""
from __future__ import annotations

import copy
import hashlib
import time
from dataclasses import dataclass

import numpy as np

from cvn_rl.experiments.dyna_esn_v1.agent import Adam, q_loss_gradient, target_max
from cvn_rl.experiments.dyna_esn_v2.agent import ControlledDynaESN

ROLES = ('real_only', 'semantic', 'random_equal')


def array_hash(*arrays):
    digest = hashlib.sha256()
    for value in arrays:
        x = np.ascontiguousarray(value)
        digest.update(str(x.dtype).encode())
        digest.update(str(x.shape).encode())
        digest.update(x.tobytes())
    return digest.hexdigest()


def selected_sets(numerical, semantic, rng):
    pool = np.flatnonzero(numerical)
    kept = np.flatnonzero(numerical & semantic)
    if len(kept) == 0:
        random = np.empty(0, dtype=np.int64)
    elif len(kept) == len(pool):
        random = pool.copy()
    else:
        random = np.sort(rng.choice(pool, len(kept), replace=False))
    return kept, random


@dataclass
class Readout:
    wq: np.ndarray
    target: np.ndarray
    optimizer: Adam
    real_presentations: int = 0
    model_presentations: int = 0
    seconds: float = 0.


class PairedDynaSystem(ControlledDynaESN):
    name = 'dyna_esn_common_data_attribution_v3'

    def __init__(self, m, n, seed, features, settings, thresholds=None, rng_tags=None):
        super().__init__(m, n, seed, features, settings, thresholds)
        if settings['observation_scaling'] != 'sqrt_d' or settings['project_readouts'] or settings['semantic_guard']:
            raise ValueError('v3 requires the registered B collector/codec settings')
        tags = rng_tags or dict(model=3101, q_batches=3102, selector=3103)
        self.model_rng = np.random.default_rng(np.random.SeedSequence([seed, tags['model']]))
        self.q_batch_rng = np.random.default_rng(np.random.SeedSequence([seed, tags['q_batches']]))
        self.selector_rng = np.random.default_rng(np.random.SeedSequence([seed, tags['selector']]))
        # self.rng remains the original post-initialization behavior-only RNG.
        self.branches = {role: Readout(self.wq.copy(), self.wq.copy(), Adam.zeros(self.wq)) for role in ROLES}
        self.initial_behavior_hash = self.behavior_hash()
        self.initial_fixed_hash = self.fixed_hash()

    def behavior_hash(self):
        return array_hash(self.wq, self.target)

    def parameter_hash(self):
        arrays = [self.win, self.wrec, self.ein, self.erec, self.wq, self.we, self.target]
        for branch in getattr(self, 'branches', {}).values():
            arrays.extend([branch.wq, branch.target])
        return array_hash(*arrays)

    def evaluation_agent(self, role):
        # A separate value object: evaluation never operates on the live system.
        branch = self.branches[role]
        agent = ControlledDynaESN(self.m, self.n, self.seed, self.codec.features, self.settings, self.codec.thresholds)
        for key in ('win', 'wrec', 'ein', 'erec', 'we'):
            setattr(agent, key, getattr(self, key).copy())
        agent.wq, agent.target = branch.wq.copy(), branch.target.copy()
        agent.q_optimizer, agent.e_optimizer = copy.deepcopy(branch.optimizer), copy.deepcopy(self.e_optimizer)
        agent.env_steps, agent.blocks = self.env_steps, self.blocks
        agent.eval_mode = True
        agent.reset_episode()
        return agent

    def train_block(self):
        if not self.buffer or self.eval_mode:
            raise ValueError('empty/evaluation training block')
        s = self.settings
        data = {key: np.concatenate([row[key] for row in self.buffer]) for key in self.buffer[0]}
        count = len(data['actions'])
        labels = np.column_stack([data['next_encoded'], data['rewards']])
        batches = max(1, int(np.ceil(count / s['batch_size'])))
        start_updates = {role: branch.optimizer.t for role, branch in self.branches.items()}
        real_targets = {}
        for role, branch in self.branches.items():
            branch.target = branch.wq.copy()
            real_targets[role] = target_max(branch.target, data['next_hidden'], data['next_mask'],
                                            data['rewards'], data['done'], s['gamma'])
        epoch_rows = []
        totals = {role: dict(numerical=0, retained=0, retained_feasible=0, retained_wrong=0) for role in ROLES}
        feasible = data['next_mask'][:, 1:].any(axis=1)
        model_loss = 0.
        for epoch in range(int(s['epochs'])):
            started = time.perf_counter()
            preupdate_hash = array_hash(self.we)
            raw = data['model_hidden'] @ self.we.T
            if not np.isfinite(raw).all():
                raise FloatingPointError('nonfinite shared model prediction')
            prediction = raw.copy()
            prediction[:, :self.d] = self.codec.project_prediction(raw[:, :self.d], data['current_obs'])
            prediction[:, -1] = np.clip(raw[:, -1], -1, 1)
            errors, numerical, semantic, _, masks = self.classify(prediction, labels, data['next_mask'])
            selected, random = selected_sets(numerical, semantic, self.selector_rng)
            k = len(selected)
            if len(random) != k or np.unique(random).size != k or not numerical[random].all():
                raise AssertionError('random sample quota/subset mismatch')
            members = {'real_only': np.empty(0, dtype=np.int64), 'semantic': selected, 'random_equal': random}
            self.generated += count
            self.accepted += k  # shared semantic quota, not a per-policy count
            for batch in np.array_split(self.model_rng.permutation(count), batches):
                error = data['model_hidden'][batch] @ self.we.T - labels[batch]
                gradient = 2 / len(batch) * error.T @ data['model_hidden'][batch]
                model_loss = float(np.mean(np.sum(error ** 2, axis=1)))
                self.e_optimizer.step(self.we, gradient, s['learning_rate'])
            self.model_seconds += time.perf_counter() - started
            # One common real ordering and augmented POSITION ordering. Roles do
            # not draw RNGs; random member selection has an independent stream.
            real_order = self.q_batch_rng.permutation(count)
            aug_order = self.q_batch_rng.permutation(k)
            real_batches, aug_batches = np.array_split(real_order, batches), np.array_split(aug_order, batches)
            synthetic_targets = {}
            for role, indices in members.items():
                if len(indices):
                    next_z = prediction[indices, :self.d]
                    next_h = np.tanh(next_z @ self.win.T + data['hidden'][indices] @ self.wrec.T)
                    synthetic_targets[role] = target_max(self.branches[role].target, next_h, masks[indices],
                        prediction[indices, -1], data['done'][indices], s['gamma'])
            before_epoch = {role: branch.optimizer.t for role, branch in self.branches.items()}
            for role, branch in self.branches.items():
                started = time.perf_counter()
                indices = members[role]
                for real_batch, aug_positions in zip(real_batches, aug_batches):
                    hidden, actions, targets = data['hidden'][real_batch], data['actions'][real_batch], real_targets[role][real_batch]
                    if len(indices) and len(aug_positions):
                        augmentation = indices[aug_positions]
                        hidden = np.concatenate([hidden, data['hidden'][augmentation]])
                        actions = np.concatenate([actions, data['actions'][augmentation]])
                        targets = np.concatenate([targets, synthetic_targets[role][aug_positions]])
                    _, gradient = q_loss_gradient(branch.wq, hidden, actions, targets)
                    branch.optimizer.step(branch.wq, gradient, s['learning_rate'])
                branch.real_presentations += count
                branch.model_presentations += len(indices)
                branch.seconds += time.perf_counter() - started
                if not np.isfinite(branch.wq).all():
                    raise FloatingPointError('nonfinite Q readout')
                totals[role]['numerical'] += int(numerical.sum())
                totals[role]['retained'] += len(indices)
                totals[role]['retained_feasible'] += int(feasible[indices].sum())
                totals[role]['retained_wrong'] += int((~semantic[indices]).sum())
            updates = {role: branch.optimizer.t - before_epoch[role] for role, branch in self.branches.items()}
            if set(updates.values()) != {batches}:
                raise AssertionError('unpaired optimizer step budget')
            if not np.isfinite(self.we).all():
                raise FloatingPointError('nonfinite shared model readout')
            epoch_rows.append(dict(epoch=epoch + 1, real_count=count, numerical_count=int(numerical.sum()),
                semantic_count=int(semantic.sum()), quota=k, semantic_selected_count=k, random_selected_count=len(random),
                semantic_selected_sha=array_hash(selected), random_selected_sha=array_hash(random),
                real_order_sha=array_hash(real_order), augmentation_order_sha=array_hash(aug_order),
                real_batch_sizes=[len(b) for b in real_batches], augmented_batch_sizes=[len(b) for b in aug_batches],
                optimizer_updates=updates, model_preupdate_sha=preupdate_hash,
                canonical_model_error_mean=float(np.mean(errors)),
                semantic_feasible_count=int(feasible[selected].sum()), random_feasible_count=int(feasible[random].sum()),
                random_semantic_wrong_count=int((~semantic[random]).sum())))
        self.blocks += 1
        self.real_presentations += count * int(s['epochs'])  # common data presentation count
        self.synthetic_presentations += 2 * sum(row['quota'] for row in epoch_rows)
        self.buffer.clear()
        if self.fixed_hash() != self.initial_fixed_hash or self.behavior_hash() != self.initial_behavior_hash:
            raise AssertionError('fixed reservoir or behavior readout changed')
        result = dict(block=self.blocks, joint_slots=self.env_steps, unique_real_transitions=self.unique_real_seen,
            real_transitions_in_block=count, shared_generated_in_block=count * int(s['epochs']),
            shared_generated_total=self.generated, shared_semantic_quota_total=self.accepted,
            common_real_presentations=self.real_presentations,
            total_branch_model_presentations=self.synthetic_presentations,
            shared_model_gradient_updates=self.e_optimizer.t,
            shared_model_training_seconds=self.model_seconds, model_loss_last=model_loss,
            model_output_norm=float(np.linalg.norm(self.we, 2)),
            common_data_sha=array_hash(data['hidden'], data['actions'], labels, data['next_mask']),
            fixed_reservoir_hash=self.fixed_hash(), behavior_hash=self.behavior_hash(),
            parameter_hash=self.parameter_hash(), epoch_matching=epoch_rows, branches={})
        for role, branch in self.branches.items():
            result['branches'][role] = dict(**totals[role],
                optimizer_updates_in_block=branch.optimizer.t - start_updates[role],
                optimizer_updates_total=branch.optimizer.t, real_presentations=branch.real_presentations,
                model_presentations=branch.model_presentations, training_seconds=branch.seconds,
                q_output_norm=float(np.linalg.norm(branch.wq, 2)),
                real_td_abs_error_end=float(np.mean(np.abs(np.sum(branch.wq[data['actions']] * data['hidden'], axis=1) - real_targets[role]))),
                q_parameter_sha=array_hash(branch.wq, branch.target))
        self.last_block_diagnostics = result
        return result
