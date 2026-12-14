"""Same raw-history interfaces; explicit causal readout ablation for idle prediction."""
import numpy as np
import torch
from torch import nn
from cvn_rl.predictors.attention_lstm import AttentionLSTMDQIPredictor,AttentionLSTMIdlePredictor
from .protocol import array_hash


class CausalReadout(AttentionLSTMIdlePredictor):
    def __init__(self):
        super().__init__(1,64,1,64,.1,1)
        self.output = nn.Sequential(nn.Linear(64*2+6,64),nn.SiLU(),nn.Linear(64,1))

    def forward(self,x):
        seq,_ = self.lstm(x)
        weights = torch.softmax(self.attn_score(torch.tanh(self.attn_hidden(seq))),dim=1)
        context = torch.sum(weights*seq,dim=1)
        h = x[:,:,0]
        last = h[:,-1:]
        # All six descriptors depend only on the same 50 past BS bits.
        run = torch.cumprod((h.flip(1)==last).float(),dim=1).sum(1,keepdim=True)/h.shape[1]
        transitions = (h[:,1:]!=h[:,:-1]).float().mean(1,keepdim=True)
        prev=h[:,:-1]; nxt=h[:,1:]
        idle_to_busy=((prev==1)&(nxt==0)).sum(1,keepdim=True)
        busy_to_idle=((prev==0)&(nxt==1)).sum(1,keepdim=True)
        p01=(idle_to_busy+.5)/((prev==1).sum(1,keepdim=True)+1.)
        p10=(busy_to_idle+.5)/((prev==0).sum(1,keepdim=True)+1.)
        extra=torch.cat([last,run,h.mean(1,keepdim=True),transitions,p01,p10],dim=1)
        return torch.sigmoid(self.output(self.dropout(torch.cat([context,seq[:,-1],extra],dim=1))))


def build(task,family):
    if task=='dqi':
        return AttentionLSTMDQIPredictor(40,128,1,128,.1,10)
    if family.endswith('causal_readout'):
        return CausalReadout()
    return AttentionLSTMIdlePredictor(1,64,1,64,.1,1)


def fit_scaler(features,bounded):
    f=np.concatenate([a[:5200].reshape(-1,40) for a in features]).astype(np.float64)
    mean=f.mean(0); std=np.maximum(f.std(0),1e-4)
    if bounded:
        # Existing input descriptors and units; only their numerical scaling changes.
        mean[2::4]=0; std[2::4]=20
        mean[3::4]=.5; std[3::4]=.5
    return dict(mean=mean.tolist(),std=std.tolist(),train_rows=len(f),
                kind='physical_bounded' if bounded else 'train_zscore',
                fitting_partition='train_only',input_features_unchanged=True)


def transform(x,pre):
    return ((x-np.asarray(pre['mean'],np.float32))/np.asarray(pre['std'],np.float32)).astype(np.float32)


def frozen_state(model):
    return array_hash(*[v.detach().cpu().numpy() for v in model.state_dict().values()])


def freeze(model):
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
        p.grad=None
    return frozen_state(model)


def assert_frozen(model,expected):
    if model.training or any(p.requires_grad or p.grad is not None for p in model.parameters()) or frozen_state(model)!=expected:
        raise ValueError('deployment model not frozen')


def infer(model,x,device,batch=512):
    result=[]
    with torch.inference_mode():
        for i in range(0,len(x),batch):
            result.append(model(torch.as_tensor(x[i:i+batch],dtype=torch.float32,device=device)).cpu().numpy())
    p=np.concatenate(result)
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError('invalid probability')
    return p
