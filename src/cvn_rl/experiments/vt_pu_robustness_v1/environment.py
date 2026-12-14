import numpy as np
from cvn_rl.experiments.r5c2_v2.environment import PhysicalAccessEnv, environment_config
from cvn_rl.simulation.actions import decode_action


class RobustnessEnv(PhysicalAccessEnv):
    """Pure instrumentation: physical service, masks, observations and reward unchanged."""
    def step(self, actions):
        t = self.t
        decoded = [decode_action(int(a), self.trace.num_channels) for a in actions]
        channels = np.array([a.channel for a in decoded])
        modes = np.array([a.mode for a in decoded])
        output = super().step(actions)
        record = output[3]
        ul_channel = np.zeros(self.trace.num_channels, bool)
        ol_channel = ul_channel.copy()
        for v in np.flatnonzero(record['transmitted']):
            (ul_channel if modes[v] == 'underlay' else ol_channel)[channels[v]] = True
        ul_attempt = record['attempted'] & (modes == 'underlay')
        record.update(selected_channels=channels, selected_modes=modes,
                      underlay_attempted=ul_attempt, ul_channel=ul_channel, ol_channel=ol_channel,
                      potential_interference_violation=record['actual_interference_mw'] > self.trace.pu_threshold_mw[t],
                      interference_ratio=record['actual_interference_mw'] / self.trace.pu_threshold_mw[t])
        return output


def make_env(ctx, trace, bundle, warmup):
    config = environment_config(ctx['formal']['entry'], False,
                                ctx['prepared']['references']['raw_link_q95'])
    if config['current_cqi_reference_mbps'] != 49.74780576532864:
        raise ValueError('D reference differs')
    return RobustnessEnv(trace, config, bundle, warmup)
