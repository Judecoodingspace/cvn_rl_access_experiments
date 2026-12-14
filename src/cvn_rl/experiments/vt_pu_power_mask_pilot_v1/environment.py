from copy import deepcopy
import numpy as np

from cvn_rl.experiments.r5c2_v2.environment import environment_config
from cvn_rl.experiments.vt_pu_robustness_v1.environment import RobustnessEnv
from cvn_rl.experiments.vt_pu_robustness_v1.metrics import RobustMetrics, rate
from cvn_rl.simulation.revision_physics import PhysicalBundle
from cvn_rl.simulation.revision_scenarios import spec_hash
from cvn_rl.simulation.revision_physics_spec import array_hash


def cap_variant(bundle, entry, margin):
    """Only cap arrays change, using held estimated gain, never current true gain."""
    if not np.isfinite(margin) or margin < 1:
        raise ValueError('positive protection margin >=1 required')
    if bundle.spec_hash != spec_hash(entry, 10):
        raise ValueError('source bundle/entry identity differs')
    maximum = entry['physics']['p_max_mw']
    cap = np.minimum(maximum, bundle.arrays['pu_tolerance_mw'][:, None, :] /
                     (margin * bundle.arrays['gain_pu_estimated']))
    updated = deepcopy(entry); updated['physics']['protection_margin'] = margin
    if margin == entry['physics']['protection_margin']:
        np.testing.assert_array_equal(cap, bundle.arrays['cap_mw'])
        return bundle, updated
    arrays = {**bundle.arrays, 'cap_mw': cap, 'power_cap': cap / maximum}
    return PhysicalBundle(arrays, bundle.slots, bundle.future_slots, bundle.seed,
                          bundle.split, spec_hash(updated, 10)), updated


def fixed_bundle_hash(bundle):
    return array_hash({k: v for k, v in bundle.arrays.items() if k not in {'cap_mw', 'power_cap'}})


def fixed_trace_hash(trace):
    return array_hash({k: v for k, v in vars(trace).items() if isinstance(v, np.ndarray)
                       and k not in {'power_cap', 'transmit_power_cap_mw'}})


def make_env(base, trace, bundle, variant, warmup):
    config = environment_config(base['formal']['entry'], False,
                                base['prepared']['references']['raw_link_q95'])
    config['action_mask_thresholds'].update(underlay_power_cap_min=variant['power_floor'],
        overlay_theta_min=variant['overlay_theta_min'], underlay_theta_min=None)
    return RobustnessEnv(trace, config, bundle, warmup)


class PowerMaskMetrics(RobustMetrics):
    def __init__(self):
        super().__init__()
        self.configured = dict(configured_ul_feasible_count=0, configured_ol_mode_feasible_count=0,
            low_power_ul_transmissions=0, low_power_ul_served_bits=0., severe_ul_active_count=0)

    def add(self, env, observations, infos, actions, reward, record, pre_backlog):
        super().add(env, observations, infos, actions, reward, record, pre_backlog)
        t = record['t']; thresholds = env.config['action_mask_thresholds']
        self.configured['configured_ul_feasible_count'] += int(
            (env.trace.power_cap[t] > thresholds['underlay_power_cap_min']).sum())
        ol = env.trace.sensing_idle[t] > thresholds['sensing_idle_min']
        if thresholds['overlay_theta_min'] is not None:
            ol = ol & (env.trace.theta[t][None, :] > thresholds['overlay_theta_min'])
        self.configured['configured_ol_mode_feasible_count'] += int(ol.sum())
        ul = record['underlay_transmitted']
        low = ul & (record['transmit_power_mw'] <= .2 * env.config['underlay_power']['p_max_mw'])
        self.configured['low_power_ul_transmissions'] += int(low.sum())
        self.configured['low_power_ul_served_bits'] += float(record['served_bits'][low].sum())
        self.configured['severe_ul_active_count'] += int((record['ul_channel'] &
            record['pu_busy_channels'] & (record['interference_ratio'] > 4)).sum())

    def metrics(self):
        result = super().metrics()
        result.update(self.configured)
        result.update(configured_ul_feasible_fraction=rate(
            result['configured_ul_feasible_count'], result['candidate_count']),
            configured_ol_mode_feasible_fraction=rate(
                result['configured_ol_mode_feasible_count'], result['candidate_count']),
            severe_ul_active_rate=rate(result['severe_ul_active_count'], result['ul_active_channel_slots']),
            legacy_ul_feasibility_threshold=.2)
        return result
