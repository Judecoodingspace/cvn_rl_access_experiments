import numpy as np
from cvn_rl.experiments.r5c2_training_diagnostics.instrumentation import Behavior


def rate(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def violation_counts(record):
    busy = record['pu_busy_channels']
    active_v = record['pu_violation_per_channel']
    potential = record['potential_interference_violation']
    ul, ol = record['ul_channel'], record['ol_channel']
    return dict(ul_active_channel_slots=int((ul & busy).sum()),
                ol_active_channel_slots=int((ol & busy).sum()),
                ul_interference_count=int((active_v & ul).sum()),
                ol_interference_count=int((active_v & ol).sum()),
                ol_access_count=int((busy & ol).sum()),
                potential_interference_count=int(potential.sum()),
                potential_ul_interference_count=int((potential & ul).sum()))


class RobustMetrics(Behavior):
    def __init__(self):
        super().__init__()
        self.extra = dict(ul_active_channel_slots=0, ol_active_channel_slots=0,
                          ul_interference_count=0, ol_interference_count=0, ol_access_count=0,
                          potential_interference_count=0, potential_ul_interference_count=0,
                          underlay_attempts=0, ul_cap_limited_count=0, candidate_cap_limited_count=0,
                          candidate_count=0, overlay_served_bits=0., underlay_served_bits=0.)
        self.samples = {k: [] for k in ['ul_power_fraction', 'ul_cap_fraction', 'ul_true_over_hat_db',
                                       'ul_interference_ratio', 'ul_active_interference_ratio']}

    def add(self, env, observations, infos, actions, reward, record, pre_backlog):
        super().add(env, observations, infos, actions, reward, record, pre_backlog)
        for k, v in violation_counts(record).items():
            self.extra[k] += v
        ul = record['underlay_transmitted']; ol = record['overlay_transmitted']; t = record['t']
        self.extra['underlay_attempts'] += int(record['underlay_attempted'].sum())
        self.extra['overlay_served_bits'] += float(record['served_bits'][ol].sum())
        self.extra['underlay_served_bits'] += float(record['served_bits'][ul].sum())
        caps = env.trace.transmit_power_cap_mw[t]
        maximum = env.config['underlay_power']['p_max_mw']
        ceiling = maximum * env.config['underlay_power']['service_power_ceiling_fraction']
        self.extra['candidate_count'] += caps.size
        self.extra['candidate_cap_limited_count'] += int((caps < maximum).sum())
        users = np.flatnonzero(ul); channels = record['selected_channels'][users]
        if len(users):
            cap = caps[users, channels]
            power = record['transmit_power_mw'][users]
            true = env.trace.su_pu_gain_true[t, users, channels]
            estimated = env.trace.su_pu_gain_hat[t, users, channels]
            busy = record['pu_busy_channels'][channels]
            ratios = record['interference_ratio'][channels]
            self.extra['ul_cap_limited_count'] += int((cap < ceiling).sum())
            for k, value in dict(ul_power_fraction=power / maximum, ul_cap_fraction=cap / maximum,
                                 ul_true_over_hat_db=10*np.log10(true / estimated),
                                 ul_interference_ratio=ratios,
                                 ul_active_interference_ratio=ratios[busy]).items():
                self.samples[k].append(value.copy())

    def metrics(self):
        result = super().metrics()
        result.update(self.extra)
        for k, (num, den) in {
            'plr': ('dropped_packets', 'generated_packets'),
            'pu_access_rate': ('pu_access_count', 'transmission_count'),
            'pu_active_interference_rate': ('pu_interference_count', 'busy_channel_slots'),
            'underlay_interference_rate': ('ul_interference_count', 'underlay_transmissions'),
            'underlay_active_interference_rate': ('ul_interference_count', 'ul_active_channel_slots'),
            'overlay_interference_rate': ('ol_interference_count', 'overlay_transmissions'),
            'overlay_active_interference_rate': ('ol_interference_count', 'ol_active_channel_slots'),
            'overlay_access_rate': ('ol_access_count', 'overlay_transmissions'),
            'potential_interference_rate': ('potential_interference_count', 'channel_slots'),
            'potential_underlay_interference_rate': ('potential_ul_interference_count', 'underlay_transmissions'),
            'voluntary_idle_rate': ('voluntary_no_access', 'feasible_backlog_decisions'),
            'forced_idle_rate': ('forced_no_access', 'backlog_decisions'),
            'ul_cap_limited_rate': ('ul_cap_limited_count', 'underlay_transmissions'),
            'candidate_cap_limited_rate': ('candidate_cap_limited_count', 'candidate_count'),
        }.items():
            result[k] = rate(result[num], result[den])
        if result['pu_interference_count'] != result['ul_interference_count'] + result['ol_interference_count']:
            raise AssertionError('mode interference attribution does not balance')
        if result['pu_access_count'] != result['ol_access_count'] + result['ul_interference_count']:
            raise AssertionError('access/interference definitions disagree')
        if not np.isclose(result['served_bits'], result['overlay_served_bits'] + result['underlay_served_bits']):
            raise AssertionError('mode served bits do not balance')
        result['sample_distributions'] = {}
        for k, rows in self.samples.items():
            x = np.concatenate(rows) if rows else np.empty(0)
            edges = (np.r_[-np.inf, np.arange(-40, 42, 2), np.inf] if k.endswith('_db') else
                     np.r_[-np.inf, 0., .1, .2, .5, 1., 2., 4., 8., 16., np.inf])
            hist, _ = np.histogram(x, bins=edges)
            result['sample_distributions'][k] = dict(count=int(x.size),
                mean=float(x.mean()) if x.size else None,
                q05=float(np.quantile(x, .05)) if x.size else None,
                q50=float(np.quantile(x, .5)) if x.size else None,
                q95=float(np.quantile(x, .95)) if x.size else None,
                q99=float(np.quantile(x, .99)) if x.size else None,
                max=float(x.max()) if x.size else None,
                histogram_counts=hist.tolist(),
                histogram_edges=[float(v) if np.isfinite(v) else None for v in edges],
                first_last_bins='unbounded tails')
        return result
