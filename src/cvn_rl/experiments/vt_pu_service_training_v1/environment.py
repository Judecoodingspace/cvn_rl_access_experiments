"""Service admission consumes only existing causal observations and held caps."""
import numpy as np

from cvn_rl.experiments.r5c2_v2.environment import environment_config
from cvn_rl.experiments.vt_pu_contention_pilot_v1.environment import estimate_bits
from cvn_rl.experiments.vt_pu_joint_protection_pilot_v1.environment import ProtectionEnv, ProtectionMetrics
from cvn_rl.experiments.vt_pu_robustness_v1.metrics import rate

ADMISSIONS = ['power_0p2', 'service_3200b']


def service_admission(observations, caps, bandwidth, reference, maximum, ceiling, minimum):
    if not np.isfinite(minimum) or minimum <= 0:
        raise ValueError('positive finite service threshold required')
    estimated = estimate_bits(observations, caps, bandwidth, reference, maximum, ceiling)[:, :, 1]
    # This is a noise-only t-1 CQI proxy; actual PU-to-VT interference is unknown.
    return (caps > 0) & (estimated >= minimum), estimated


class ServiceEnv(ProtectionEnv):
    def __init__(self, trace, config, bundle, score_start, bandwidth, calibration, margins,
                 admission, minimum):
        if admission not in ADMISSIONS:
            raise ValueError('unknown UL admission')
        self.ul_admission = admission
        self.service_minimum = minimum
        self.last_service = None
        super().__init__(trace, config, bundle, score_start, bandwidth, 'C3_combined', calibration, margins)

    def agent_infos(self):
        infos = super().agent_infos()  # Always preserve the verified OL review.
        t = min(self.t, self.trace.slots-1)
        passed, estimated = service_admission(self._observations(), self.trace.transmit_power_cap_mw[t],
            self.bandwidth, self.config['current_cqi_reference_mbps'],
            self.config['underlay_power']['p_max_mw'],
            self.config['underlay_power']['service_power_ceiling_fraction'], self.service_minimum)
        if self.ul_admission == 'service_3200b':
            for v, info in enumerate(infos):
                info['action_mask'][2::2] &= passed[v]
        # Pre-queue mode availability is separate from final backlogged masks.
        mode_masks = np.stack([i['switch_action_mask'][2::2] for i in infos])
        if self.ul_admission == 'service_3200b':
            mode_masks &= passed
        self.last_service = dict(estimated_bits=estimated,
            mode_candidates=int(mode_masks.sum()),
            backlog_candidates=int(sum(i['action_mask'][2::2].sum() for i in infos)))
        return infos

    def step(self, actions):
        output = super().step(actions)  # Allocation refreshes the pre-action masks.
        record = output[3]
        record['service_admission'] = {k: v.copy() if isinstance(v, np.ndarray) else v
                                       for k, v in self.last_service.items()}
        ul = np.flatnonzero(record['underlay_transmitted'])
        if len(ul):
            channels = record['selected_channels'][ul]
            if np.any(record['transmit_power_mw'][ul] >
                      self.trace.transmit_power_cap_mw[record['t'], ul, channels] + 1e-12):
                raise AssertionError('UL exceeded the unchanged calibrated cap')
        return output


def make_env(base, trace, bundle, parameters, margins, admission, minimum=3200., warmup=500):
    cfg = environment_config(base['formal']['entry'], False, base['prepared']['references']['raw_link_q95'])
    cfg['action_mask_thresholds'].update(underlay_power_cap_min=.2 if admission=='power_0p2' else 0.,
        overlay_theta_min=.5, underlay_theta_min=None)
    bandwidth = np.resize(base['formal']['entry']['physics']['bandwidth_mhz'], trace.num_channels)
    return ServiceEnv(trace, cfg, bundle, warmup, bandwidth, parameters, margins, admission, minimum)


class ServiceMetrics(ProtectionMetrics):
    def __init__(self):
        super().__init__()
        self.service_counters = dict(admission_ul_mode_candidates=0, admission_ul_backlog_candidates=0,
            ul_service_proxy_bits_sum=0., ul_service_actual_bits_sum=0.,
            ul_service_proxy_absolute_error_sum=0., ul_below_service_threshold_count=0,
            ul_zero_service_count=0)

    def add(self, env, observations, infos, actions, reward, record, pre_backlog):
        super().add(env, observations, infos, actions, reward, record, pre_backlog)
        c = self.service_counters; s = record['service_admission']
        c['admission_ul_mode_candidates'] += s['mode_candidates']
        c['admission_ul_backlog_candidates'] += s['backlog_candidates']
        users = np.flatnonzero(record['underlay_transmitted']); channels = record['selected_channels'][users]
        estimated = s['estimated_bits'][users, channels]; actual = record['served_bits'][users]
        c['ul_service_proxy_bits_sum'] += float(estimated.sum())
        c['ul_service_actual_bits_sum'] += float(actual.sum())
        c['ul_service_proxy_absolute_error_sum'] += float(np.abs(estimated-actual).sum())
        c['ul_below_service_threshold_count'] += int((actual < env.service_minimum).sum())
        c['ul_zero_service_count'] += int((actual <= 1e-9).sum())

    def metrics(self):
        r = super().metrics(); r.update(self.service_counters); c = self.service_counters
        r.update(admission_ul_mode_feasible_fraction=rate(c['admission_ul_mode_candidates'], r['candidate_count']),
            admission_ul_backlog_feasible_fraction=rate(c['admission_ul_backlog_candidates'], r['candidate_count']),
            ul_mean_proxy_bits=rate(c['ul_service_proxy_bits_sum'], r['underlay_transmissions']),
            ul_mean_actual_bits=rate(c['ul_service_actual_bits_sum'], r['underlay_transmissions']),
            ul_service_proxy_mae_bits=rate(c['ul_service_proxy_absolute_error_sum'], r['underlay_transmissions']),
            ul_below_service_threshold_fraction=rate(c['ul_below_service_threshold_count'],r['underlay_transmissions']),
            ul_zero_service_fraction=rate(c['ul_zero_service_count'],r['underlay_transmissions']))
        return r
