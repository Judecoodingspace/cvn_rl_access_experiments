"""Only past pilot samples and explicitly legal current noisy sensing/caps."""
from collections import deque
import warnings
import numpy as np
from .schemas import MeasurementView, frozen


def feature_row(arrays, s, previous=None):
    report = arrays['report_mask'][s]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        snr = np.nanquantile(np.where(report, arrays['snr_db'][s], np.nan), .1, axis=0, method='linear')
        rss = np.nanquantile(np.where(report, arrays['rss_dbm'][s], np.nan), .1, axis=0, method='linear')
    result = np.stack([snr, rss, arrays['bandwidth_mhz'][s], arrays['rho'][s]], axis=-1).reshape(40)
    missing = ~np.isfinite(result)
    result[missing] = np.asarray(previous)[missing] if previous is not None else 0.
    return result.astype(np.float32)


class Measurements:
    def __init__(self, bundle, cqi_reference):
        if not np.isfinite(cqi_reference) or cqi_reference <= 0:
            raise ValueError('positive train-only CQI reference required')
        self.bundle = bundle; self.reference = cqi_reference
        self.features = deque(maxlen=200); self.idle = deque(maxlen=50); self.amplitude = deque(maxlen=5)
        self.last_t = -1

    def at(self, t):
        if t != self.last_t+1:
            raise RuntimeError('measurement clock must advance once per slot')
        self.last_t = t; a = self.bundle.arrays
        if t:
            self.features.append(feature_row(a, t-1, self.features[-1] if self.features else None))
            self.idle.append((~a['occupancy'][t-1]).astype(np.float32))
            self.amplitude.append(np.sqrt(a['gain_bs_true'][t-1]).astype(np.float32))
        return MeasurementView(t, t-1, frozen(np.array(self.features).reshape(-1,40)),
            frozen(np.array(self.idle).reshape(-1,10)), frozen(np.array(self.amplitude).reshape(-1,10,10)),
            frozen(np.clip(a['rate_mbps'][t-1]/self.reference,0,1) if t else np.full((10,10),.5)),
            frozen(a['sensing_idle'][t]), frozen(a['cap_mw'][t]),
            frozen(a['rho'][t-1] if t else np.zeros(10)))
