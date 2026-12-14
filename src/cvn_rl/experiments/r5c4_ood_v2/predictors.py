"""Strict frozen loading and history-only forward calls; no optimizers."""
import numpy as np
import torch
from cvn_rl.experiments.r5c2_v2.predictor import FrozenDQIV2
from cvn_rl.predictors.frozen_predictor import FrozenPredictor
from .protocol import ROOT,read,sha,array_hash,progress
from .targets import UPDATES


class Pair:
    def __init__(self,ctx):
        self.ctx = ctx
        c = ctx['contract']
        d = c['models']['dqi']
        path = ROOT/d['path']
        meta = read(path.with_suffix('.meta.json'))
        if sha(path) != d['sha256'] or meta['r_ref_mbps'] != d['r_ref_mbps']:
            raise ValueError('DQI source identity')
        pre = read(ROOT/d['preprocessing_path'])
        self.dqi = FrozenDQIV2(path,meta,pre,device='cpu')
        o = c['models']['occupancy']
        self.occ = FrozenPredictor(ROOT/o['path'],device='cpu',expected_sha256=o['sha256'],
                                   expected_input_source='bs_true_idle_history')
        for model in [self.dqi.model,self.occ.model]:
            model.eval()
            for p in model.parameters():
                p.requires_grad_(False)
        self.initial = self.state()
        self.reference = d['r_ref_mbps']
        self.dqi_windows = 0
        self.occupancy_windows = 0

    def state(self):
        return [array_hash(*[v.detach().cpu().numpy() for v in m.state_dict().values()])
                for m in [self.dqi.model,self.occ.model]]

    def assert_frozen(self):
        if self.state() != self.initial:
            raise ValueError('predictor parameters changed')
        for model in [self.dqi.model,self.occ.model]:
            if model.training or any(p.grad is not None or p.requires_grad for p in model.parameters()):
                raise ValueError('predictor training/gradient state changed')

    def predict_dqi(self, features, updates=UPDATES, batch=None, notify=None):
        updates = np.asarray(updates)
        if features.shape != (5300,10,4) or np.any(updates<200) or np.any(updates>=5200):
            raise ValueError('DQI history/update bounds')
        batch = batch or self.ctx['cfg']['batch_size']
        flat = features.reshape(-1,40)
        outputs = []
        with torch.no_grad():
            for i in range(0,len(updates),batch):
                x = np.stack([(flat[t-200:t]-self.dqi.mean)/self.dqi.std for t in updates[i:i+batch]])
                p = self.dqi.model(torch.as_tensor(x,dtype=torch.float32)).numpy()
                outputs.append(p)
                if notify: notify(min(i+batch,len(updates)),len(updates))
        self.dqi_windows += len(updates)
        p = np.concatenate(outputs)
        self.validate(p)
        return p

    def predict_occupancy(self, idle, updates=UPDATES, batch=None, notify=None):
        updates = np.asarray(updates)
        if idle.shape != (5300,10) or np.any(updates<50) or np.any(updates>=5200):
            raise ValueError('occupancy history/update bounds')
        batch = batch or self.ctx['cfg']['batch_size']
        x = np.stack([idle[t-50:t].T for t in updates]).reshape(-1,50,1).astype(np.float32)
        outputs = []
        with torch.no_grad():
            for i in range(0,len(x),batch):
                outputs.append(self.occ.model(torch.from_numpy(x[i:i+batch])).numpy())
                if notify: notify(min(i+batch,len(x))//10,len(updates))
        self.occupancy_windows += len(x)
        p = np.concatenate(outputs).reshape(-1,10)
        self.validate(p)
        return p

    @staticmethod
    def validate(p):
        if not np.isfinite(p).all() or np.any((p<0)|(p>1)):
            raise ValueError('nonfinite/out-of-range prediction')
