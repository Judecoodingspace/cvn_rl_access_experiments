"""Per-VT causal reservoir state with shared masked DDQN readout learning."""
from collections import deque
from dataclasses import replace
import copy
import numpy as np
import torch
from cvn_rl.agents.shared_multi import SharedDQNAgent
from ..r5c1_framework_v1.protocol import seed, initialized, tree_hash
from ..r5c1_framework_v1.runner import prepared, paths
from ..r5c1_framework_v1.predictors import T00
from ..r5c1_framework_v1.schemas import frozen
from ..r5c1_framework_v3.guidance import Guidance
from ..r5c1_framework_v4.engine import Engine as V4Engine, Learner as V4Learner, Agents as V4Agents
from ..r5c1_framework_v4.engine import frozen_weights as q_weights, state_hash


class Learner(V4Learner):
    def __init__(self, root, recipe, controls, backbone):
        super().__init__(root, 'A2', recipe, controls)
        with initialized(seed(root, 'A2')):
            self.core = SharedDQNAgent('A2_ESN_v5', 10, 10, seed(root, 'A2'),
                double_q=True, esn=True, q_head='linear', learning_rate=recipe['proposed_shared']['lr'],
                gamma=recipe['proposed_shared']['gamma'], **backbone)
            self.core.device = torch.device('cpu')
            self.core._ensure_initialized(np.zeros((10,77),np.float32))
        self.core.rng = np.random.default_rng(seed(root, 'A2', purpose='replay'))
        self.core.replay.rng = self.core.rng
        self.encoder_last_slot = np.full(10, -1, np.int64)
        self.encoder_calls = 0

    def reset_encoder(self):
        self.core.reset_episode()
        self.encoder_last_slot.fill(-1)
        self.encoder_calls = 0

    def encode(self, vehicle, slot, observation):
        if not 0 <= vehicle < 10 or slot <= self.encoder_last_slot[vehicle]:
            raise ValueError('reservoir must advance once per VT at its real decision turn')
        x = np.asarray(observation, np.float32)
        if x.shape != (77,) or not np.isfinite(x).all(): raise ValueError('raw OL schema changed')
        core = self.core; previous = core.reservoir_states[vehicle]
        candidate = np.tanh(x @ core.win.T + previous @ core.wres.T)
        hidden = ((1-core.reservoir_leak)*previous + core.reservoir_leak*candidate).astype(np.float32)
        core.reservoir_states[vehicle] = hidden
        self.encoder_last_slot[vehicle] = slot; self.encoder_calls += 1
        return np.concatenate([x, hidden]).astype(np.float32)


class Agents(V4Agents):
    def __init__(self, root, recipe, controls, backbone):
        self.row = 'A2'; self.root = root; self.eval_mode = False
        self.members = [Learner(root, recipe, controls, backbone)]

    def reset(self):
        self.members[0].reset_encoder()


class Engine(V4Engine):
    def __init__(self, root, guide, reference, recipe, controls, backbone):
        super().__init__('A2', root, guide, reference, recipe, controls)
        self.backbone = copy.deepcopy(backbone)
        self.agents = Agents(root, recipe, controls, backbone)

    def decision_context(self, view, vehicle, free, position):
        raw = super().decision_context(view, vehicle, free, position)
        encoded = self.agents.members[0].encode(vehicle, view.t, raw.observation)
        # All control calculations used the original 77 fields before encoding.
        return replace(raw, observation=frozen(encoded))

    def policy_hash(self):
        core = self.agents.members[0].core
        return tree_hash({'method':'r5c1_OL_ESN_v5','v4_identity':super().policy_hash(),
            'backbone':self.backbone,'win':core.win,'wres':core.wres,
            'encoding':'raw77_concat_per_VT_reservoir128_at_actual_turn'})


def frozen_weights(engine):
    core = engine.agents.members[0].core
    return tree_hash({'Q':q_weights(engine),'win':core.win,'wres':core.wres,'backbone':engine.backbone})


def build(root, spec):
    pu,mcp,scale,reference = prepared(paths(),True)
    guide = Guidance('A2',T00(),pu,mcp,scale)
    return Engine(root,guide,reference,spec['recipe'],spec['controls'],spec['backbone'])


def evaluate(parent, physical_seed, score_slots=2500):
    before = state_hash(parent)
    thin = copy.copy(parent.agents); thin.members = []
    for old in parent.agents.members:
        a = copy.copy(old); a.core = copy.copy(old.core)
        a.core.replay = copy.copy(old.core.replay); a.core.replay.data = deque()
        a.core.optimizer = None; thin.members.append(a)
    clone = Engine.__new__(Engine); clone.__dict__.update(parent.__dict__)
    clone.agents = thin.evaluation_clone(physical_seed,parent.controlled)
    clone.guide = copy.deepcopy(parent.guide); clone.training = False
    clone.costs = {}; clone.signal_requirements = {}; clone.har_remaining = clone.har_target = 0; clone.env = None
    clone.start(physical_seed,500+score_slots,200,500,'v5_validation')
    frozen_before = frozen_weights(clone)
    result = clone.run()
    if frozen_weights(clone) != frozen_before or state_hash(parent) != before:
        raise AssertionError('evaluation changed model or parent complete training state')
    assert clone.agents.members[0].encoder_calls == 10*(300+score_slots)
    return {'row':'A2','checkpoint':parent.controlled,'seed':physical_seed,'score':result,
        'physical_hash':clone.physical_hash,'control_cap_hash':clone.control_cap_hash,
        'costs':clone.costs,'signal_requirements':clone.signal_requirements,'online_updates':0,
        'frozen_ESN_and_readout':frozen_before,'reservoir_decision_calls':clone.agents.members[0].encoder_calls}
