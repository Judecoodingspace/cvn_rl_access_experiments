"""H1 neural occupancy runs every slot; DQI retains its original 10-slot clock."""
import numpy as np
import torch
from ..r5c1_framework_v1.predictors import Guidance as BaseGuidance


class Guidance(BaseGuidance):
    def update(self, view, active):
        if self.row not in ['A2', 'B2']:
            return super().update(view, active)
        t = view.t
        if view.cutoff != t-1:
            raise ValueError('measurement input cutoff is not t-1')
        if t >= 50:
            with torch.no_grad():
                self.theta = self.pu_model(torch.tensor(view.idle_history.T[:, :, None].copy(), dtype=torch.float32)).reshape(10).numpy()
            self.theta_source = t
        if t >= 200 and t % 10 == 0:
            self.raw_dqi = np.asarray(self.dqi_model(view.features))
            self.rho = view.rho.copy(); self.dqi_source = t
