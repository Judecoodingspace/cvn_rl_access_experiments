"""Frozen candidate deployment interface; no optimizer, fitting or environment parameters."""
import numpy as np
from .protocol import output,read,require_frozen
from .engine import load_candidate
from .models import infer,transform,assert_frozen


class FrozenCandidates:
    def __init__(self,device='cpu'):
        frozen=require_frozen(); self.device=device; self.models={}
        records=read(output()/'training_summary.json')
        for task in ['dqi','occupancy']:
            selected=frozen['selected'][task]
            record=next(r for r in records if r['task']==task and r['model_path']==selected['model_path'])
            self.models[task]=load_candidate(record,device)

    def dqi(self,past_descriptors):
        """Past [200,10,4] descriptors, ending at u-1 -> ten future-window DQI values."""
        x=np.asarray(past_descriptors,np.float32)
        if x.shape!=(200,10,4) or not np.isfinite(x).all():
            raise ValueError('expected 200x10x4 finite past descriptors')
        model,state,pre=self.models['dqi']
        p=infer(model,transform(x.reshape(1,200,40),pre),self.device)[0]
        assert_frozen(model,state)
        return p

    def idle(self,past_idle):
        """Past [50,10] BS idle bits, ending at u-1 -> ten one-step idle probabilities."""
        x=np.asarray(past_idle,np.float32)
        if x.shape!=(50,10) or not np.all((x==0)|(x==1)):
            raise ValueError('expected 50x10 binary past idle states')
        model,state,_=self.models['occupancy']
        p=infer(model,x.T[:,:,None].copy(),self.device).reshape(10)
        assert_frozen(model,state)
        return p
