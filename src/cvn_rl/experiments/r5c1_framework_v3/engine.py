"""Causal v3 context, derived cap, complete restart and isolated evaluation."""
import copy
from dataclasses import replace
import numpy as np
from ..r5c1_framework_v1.engine import Engine as BaseEngine
from ..r5c1_framework_v1.observations import context as base_context
from ..r5c1_framework_v1.schemas import frozen
from ..r5c1_framework_v1.protocol import tree_hash
from ..r5c1_framework_v1.runner import prepared, paths
from ..r5c1_framework_v1.predictors import T00
from ..r5c1_framework_v2_candidate.protection import robust_cap, physical_mask, proposed_mask, nominal_mask
from .collector_step import CollectorStep
from .learners import Agents
from .guidance import Guidance


class Engine(CollectorStep, BaseEngine):
    def __init__(self, row, root, guide, cqi_reference, recipe):
        super().__init__(row, root, guide, cqi_reference)
        self.recipe = copy.deepcopy(recipe)
        self.agents = Agents(row, root, recipe)

    def apply_control_cap(self):
        if self.panel == 'B':
            bundle = copy.copy(self.env.bundle); bundle.arrays = dict(bundle.arrays)
            bundle.arrays['cap_mw'] = robust_cap(bundle.arrays['cap_mw'], self.recipe['common_UL_cap_multiplier'])
            self.env.bundle = bundle; self.measurements.bundle = bundle
        self.control_cap_hash = tree_hash(self.env.bundle.arrays['cap_mw'])

    def start(self, *args, **kwargs):
        super().start(*args, **kwargs)
        # physical_hash records the shared original exogenous trace; derived cap is separately bound.
        self.apply_control_cap()
        self.last_contexts = [None]*10; self.last_proposals = []

    def __setstate__(self, state):
        super().__setstate__(state)
        if self.env is not None:
            self.apply_control_cap()

    def decision_context(self, view, vehicle, free, position):
        ctx = base_context(self.row, self.env, view, self.guide, vehicle, free, position,
                           view.t-self.passive, self.controlled)
        local = physical_mask(self.panel, view.sensing_idle[vehicle], view.cap_mw[vehicle], free, ctx.has_queue)
        if self.row in ['A2', 'B2']:
            local = proposed_mask(self.panel, local, self.guide.theta, view.sensing_idle[vehicle],
                                  self.recipe['A2']['OL_busy_posterior_threshold'])
        return replace(ctx, local_mask=frozen(local), mask=frozen(nominal_mask(local, self.panel)))

    def policy_hash(self):
        return tree_hash({'v1_core_identity': super().policy_hash(), 'v3_recipe': self.recipe})


def build(row, root_seed, spec):
    pu, mcp, scale, reference = prepared(paths(), True)
    guide = Guidance(row, T00() if row in ['A2', 'B2'] else None, pu, mcp, scale)
    return Engine(row, root_seed, guide, reference, spec['recipe'])


def evaluate(parent, physical_seed, score_slots=2500):
    before = parent.training_hash()
    clone = Engine.__new__(Engine); clone.__dict__.update(parent.__dict__)
    clone.agents = parent.agents.evaluation_clone(physical_seed, parent.controlled)
    clone.guide = copy.deepcopy(parent.guide); clone.training = False
    clone.costs = {}; clone.signal_requirements = {}; clone.har_remaining = 0; clone.har_target = 0; clone.env = None
    clone.start(physical_seed, 500+score_slots, 200, 500, 'v3_evaluation')
    q_before = tree_hash([a.table for a in clone.agents.members]) if parent.row == 'A1' else None
    weights_before = frozen_weights(clone)
    result = clone.run()
    if parent.training_hash() != before:
        raise AssertionError('evaluation changed parent training state')
    if parent.row == 'A1':
        if tree_hash([a.table for a in clone.agents.members]) != q_before:
            raise AssertionError('evaluation changed Q table')
    elif frozen_weights(clone) != weights_before:
        raise AssertionError('evaluation changed frozen learner weights')
    return {'seed': physical_seed, 'checkpoint': parent.controlled, 'row': parent.row,
            'physical_hash': clone.physical_hash, 'control_cap_hash': clone.control_cap_hash,
            'score': result, 'costs': clone.costs, 'signal_requirements': clone.signal_requirements,
            'online_updates': sum(a.online_updates for a in clone.agents.members)-sum(a.online_updates for a in parent.agents.members) if parent.row == 'A1' else 0}


def frozen_weights(engine):
    state = []
    for a in engine.agents.members:
        modules = [a.model] if engine.row == 'A1' else [a.har, a.actor, a.critic, a.target_actor, a.target_critic] if engine.row == 'B1' else [a.core.q_net, a.core.target_net]
        state.append([m.state_dict() for m in modules])
    return tree_hash(state)


def audit_event(engine, event):
    a = engine.env.bundle.arrays; t = engine.t-1
    channels = event['channels']; power = event['executed_mw']; use = channels >= 0
    expected = np.bincount(channels[use], weights=power[use]*a['gain_pu_true'][t, np.flatnonzero(use), channels[use]], minlength=10)
    if not np.allclose(expected, event['interference_mw'], atol=1e-12, rtol=1e-10):
        raise AssertionError('executed power/interference mismatch')
    if np.any((power == 0) & (event['served_bits'] != 0)):
        raise AssertionError('positive service without power')
    if engine.panel == 'B' and use.any():
        caps = a['cap_mw'][t, np.flatnonzero(use), channels[use]]
        if np.any(power[use] > caps+1e-12) or np.any(power[use] > event['proposal_mw'][use]+1e-12):
            raise AssertionError('UL power exceeds cap/request')
        if len(set(channels[power > 0])) != int((power > 0).sum()):
            raise AssertionError('UL reserved a channel twice')
