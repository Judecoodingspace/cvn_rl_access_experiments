import numpy as np
import torch
from torch import nn
from cvn_rl.predictors.attention_lstm import AttentionLSTMDQIPredictor, AttentionLSTMIdlePredictor
from .protocol import ROOT, contract, read, sha, digest, initialized, CONTRACT


class MCP(nn.Module):
    def __init__(self):
        super().__init__(); self.gru = nn.GRU(10,64,batch_first=True); self.head = nn.Linear(64,10)

    def forward(self, x):
        hidden,_ = self.gru(x)
        return nn.functional.softplus(self.head(hidden[:,-1]))


def occupancy_model():
    return AttentionLSTMIdlePredictor(1,64,1,64,.1,1)


class T00:
    def __init__(self):
        c = contract(); spec = c['proposed']['dqi']; path = ROOT/spec['model_path']
        meta = read(path.with_suffix('.meta.json'))
        pre = read(path.parents[2]/'data/preprocessing.json')
        index = read(path.parents[2]/'model_index.json')['T00']
        if sha(path) != spec['model_sha256'] or sha(path.with_suffix('.meta.json')) != index['meta_sha256']:
            raise ValueError('T00 actual weight/meta hash')
        if pre['hash'] != spec['scaler_semantic_hash'] or digest({k:v for k,v in pre.items() if k!='hash'}) != pre['hash']:
            raise ValueError('T00 scaler identity')
        if meta['preprocessing_hash'] != pre['hash'] or meta['feature_names'] != spec['features_per_channel'] or meta['history_slots'] != 200 or meta['stage'] != 'formal':
            raise ValueError('T00 feature/clock/stage mismatch')
        for key in ['target_hash','data_spec_hash','recipe_hash','preprocessing_hash']:
            if meta[key] != index['identity'][key]:
                raise ValueError(f'T00 index mismatch: {key}')
        with initialized(0):
            self.model = AttentionLSTMDQIPredictor(40,128,1,128,.1,10)
        self.model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        self.model.eval().requires_grad_(False)
        self.mean = np.asarray(pre['mean'],np.float32); self.std = np.asarray(pre['std'],np.float32)
        if self.mean.shape!=(40,) or np.any(self.std<=0):
            raise ValueError('T00 40-field scaler')

    def __call__(self, window):
        if np.shape(window) != (200,40):
            raise ValueError('T00 requires joint 200x40 causal history')
        with torch.no_grad():
            return self.model(torch.tensor((window-self.mean)/self.std)[None])[0].numpy()


def load_shared(folder, formal=False):
    from pathlib import Path
    folder = Path(folder); meta = read(folder/'meta.json')
    c = contract(); kind = meta['kind']
    if kind not in ['PU','MCP']:
        raise ValueError('unknown shared predictor identity')
    expected = c['proposed']['occupancy'] if kind=='PU' else c['quality']['MCP']
    if meta['contract_sha256']!=sha(CONTRACT) or meta['recipe_hash']!=digest(expected) or sha(folder/'model.pt')!=meta['model_sha256']:
        raise ValueError('shared model provenance/recipe drift')
    if formal and (meta['stage']!='formal' or not meta['research_evidence']):
        raise ValueError('technical shared model cannot be promoted')
    with initialized(0):
        model = occupancy_model() if kind=='PU' else MCP()
    model.load_state_dict(torch.load(folder/'model.pt',map_location='cpu',weights_only=True))
    model.eval().requires_grad_(False)
    return model, meta


class Guidance:
    def __init__(self, row, dqi=None, pu=None, mcp=None, mcp_scale=None):
        self.row=row; self.dqi_model=dqi; self.pu_model=pu; self.mcp_model=mcp
        self.mcp_scale=np.array(mcp_scale if mcp_scale is not None else np.ones(10),np.float32)
        if self.mcp_scale.shape!=(10,) or not np.all(np.isfinite(self.mcp_scale)) or np.any(self.mcp_scale<=0):
            raise ValueError('MCP positive train scale')
        self.reset()

    def reset(self):
        self.raw_dqi=np.full(10,.5); self.theta=np.full(10,.5)
        self.dqi_source=-1; self.theta_source=-1; self.rho=np.zeros(10)
        self.mcp_prediction=np.zeros((10,10),np.float32)

    def update(self, view, active):
        t=view.t
        if self.row in ['A2','B2']:
            if t>=50 and t%10==0:
                if self.pu_model is None:
                    raise ValueError('new matched neural PU required')
                x=torch.tensor(view.idle_history.T[:,:,None].copy(),dtype=torch.float32)
                with torch.no_grad():
                    self.theta=self.pu_model(x).reshape(10).numpy()
                self.theta_source=t
            if t>=200 and t%10==0:
                if self.dqi_model is None:
                    raise ValueError('T00 required')
                self.raw_dqi=np.asarray(self.dqi_model(view.features))
                self.rho=view.rho.copy(); self.dqi_source=t
        if self.row=='B1' and active:
            if self.mcp_model is None:
                raise ValueError('MCP model required')
            if len(view.amplitude_history)==5:
                x=np.transpose(view.amplitude_history,(1,0,2))/self.mcp_scale
                with torch.no_grad():
                    self.mcp_prediction=self.mcp_model(torch.tensor(x.copy(),dtype=torch.float32)).numpy()*self.mcp_scale
            else:
                self.mcp_prediction=view.amplitude_history[-1].copy() if len(view.amplitude_history) else np.zeros((10,10))

    def fresh(self, t):
        if self.dqi_source<0:
            return np.full(10,.5),0
        age=t-self.dqi_source; validity=100+900*np.clip(self.rho,0,1)
        return np.where(age>validity,0.,self.raw_dqi*np.exp(-age/validity)),age
