"""Per-VT causal online occupancy induction, retaining raw tabular TD."""
from collections import deque
import numpy as np
import torch
from torch import nn
from .protocol import initialized, seed, torch_stream
from .schemas import ActionProposal


class ReLULSTM(nn.Module):
    def __init__(self, channels=10, hidden=50):
        super().__init__(); self.hidden = hidden
        self.gates = nn.Linear(channels+hidden, 4*hidden)
        self.head = nn.Linear(hidden, channels)

    def step(self, x, h, c):
        i, f, o, candidate = self.gates(torch.cat([x,h], -1)).chunk(4, -1)
        c = torch.relu(f)*c + torch.relu(i)*torch.tanh(candidate)
        return torch.relu(o)*torch.tanh(c), c

    def forward(self, x):
        h = x.new_zeros(len(x), self.hidden); c = h.clone()
        for xt in x.unbind(1):
            h,c = self.step(xt,h,c)
        return torch.sigmoid(self.head(h))


def table_key(context):
    return int(np.sum((2**np.arange(10))*context.sensed_busy)+1024*context.has_queue)


def historical_sum(busy, served):
    ack = np.asarray(served) > 0
    if np.shape(busy)!=(10,) or ack.shape!=(10,10):
        raise ValueError('expected PU M-vector and per-VT/channel successful ACK bitmap')
    out = []
    for v in range(10):
        other = ack.copy(); other[v] = False
        value = np.asarray(busy, int)+np.any(other, axis=0).astype(int)
        if not np.all((value==0)|(value==1)):
            raise ValueError('PU + successful other-SU ACK must be disjoint')
        out.append(value.astype(np.float32))
    return np.asarray(out)


class InducedLearner:
    def __init__(self, root, vehicle):
        with initialized(seed(root,'A1',vehicle)):
            self.model = ReLULSTM()
            self.torch_rng = torch.get_rng_state().clone()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=.001)
        self.rng = np.random.default_rng(seed(root,'A1',vehicle,'explore'))
        self.sample_rng = np.random.default_rng(seed(root,'A1',vehicle,'online'))
        self.table = {}; self.windows = deque(maxlen=2048); self.history = deque(maxlen=11)
        self.q_updates = 0; self.online_updates = 0; self.eval_mode = False
        self.episode_id=0; self.label_slot=-1
        self.negative_Q_choices=0; self.decision_count=0

    def reset_episode(self, evaluation=False):
        self.history.clear()
        self.episode_id+=1; self.label_slot=-1
        if evaluation:
            self.windows.clear()

    def feedback(self, value):
        if not np.all((value==0)|(value==1)):
            raise ValueError('invalid occupancy sum')
        self.history.append(value.copy())
        self.label_slot+=1
        if len(self.history) == 11:
            a = np.array(self.history)
            self.windows.append((a[:10].copy(), a[10].copy(), self.episode_id, self.label_slot))

    def update_online(self, active_index):
        if active_index % 10 == 0 and self.windows:
            ids = self.sample_rng.choice(len(self.windows), 32, replace=len(self.windows)<32)
            x = torch.tensor(np.stack([self.windows[int(i)][0] for i in ids]), dtype=torch.float32)
            y = torch.tensor(np.stack([self.windows[int(i)][1] for i in ids]), dtype=torch.float32)
            with torch_stream(self):
                self.model.train(); self.optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.mse_loss(self.model(x), y)
                if not torch.isfinite(loss):
                    raise ValueError('nonfinite Induced online loss')
                loss.backward(); nn.utils.clip_grad_norm_(self.model.parameters(), 5, error_if_nonfinite=True)
                self.optimizer.step()
            self.online_updates += 1

    def predict(self, active_index=None):
        if active_index is not None:
            self.update_online(active_index)
        if len(self.history) < 10:
            return np.full(10,.5)
        self.model.eval()
        with torch.no_grad():
            result=self.model(torch.tensor(np.array(self.history)[-10:][None], dtype=torch.float32))[0].numpy()
        if not np.all(np.isfinite(result)) or np.any((result<0)|(result>1)):
            raise ValueError('invalid Induced probability')
        return result

    def select(self, context, prediction=None):
        p = self.predict(context.active_index) if prediction is None else prediction
        key = table_key(context)
        raw = self.table.get(key, np.zeros(11))
        scores = raw*np.r_[1.,1-p]
        legal = np.flatnonzero(context.local_mask)
        if not self.eval_mode and self.rng.random() < .05:
            action = int(self.rng.choice(legal))
        else:
            action = int(self.rng.choice(legal[scores[legal] == scores[legal].max()]))
        self.decision_count+=1; self.negative_Q_choices+=int(raw[action]<0)
        return ActionProposal(action-1, float(action>0), action)

    def observe(self, tr):
        if self.eval_mode:
            return
        key = table_key(tr.context); nxt = table_key(tr.next_context)
        q = self.table.setdefault(key, np.zeros(11))
        target = tr.reward
        if not tr.terminal:
            values = self.table.get(nxt, np.zeros(11))
            target += .9*values[tr.next_context.local_mask].max()
        q[tr.proposal.action] += .2*(target-q[tr.proposal.action]); self.q_updates += 1
