"""Causal arbitration extensions; never modify upstream arrays or environment code."""
import numpy as np

from cvn_rl.experiments.r5c2_v2.environment import environment_config
from cvn_rl.experiments.vt_pu_robustness_v1.environment import RobustnessEnv
from cvn_rl.experiments.vt_pu_power_mask_pilot_v1.environment import PowerMaskMetrics
from cvn_rl.experiments.vt_pu_robustness_v1.metrics import rate
from cvn_rl.simulation.actions import decode_action, encode_action

VARIANTS = ['A_random', 'B_queue_service', 'C_reassign']


def estimate_bits(observations, caps_mw, bandwidth_mhz, reference_mbps, maximum, ceiling):
    """Only existing observations, known cap and static radio settings are inputs.

    CQI is the same clipped t-1 noise-only link rate available to the policy.
    t=0 retains the original neutral CQI. No current channel/occupancy truth.
    Returns [vehicle, channel, OL/UL]. UL is an optimistic service proxy, not CSI.
    """
    obs = np.asarray(observations)
    m = np.asarray(caps_mw).shape[1]
    bandwidth = np.asarray(bandwidth_mhz)[None, :]
    previous_rate = obs[:, 2*m:3*m] * reference_mbps
    snr = np.expm1(np.log(2.) * previous_rate / bandwidth)
    ul_power = np.minimum(caps_mw, ceiling * maximum) / maximum
    ol = previous_rate * np.clip(obs[:, m:2*m], 0, 1)
    ul = bandwidth * np.log2(1 + snr * ul_power)
    return np.stack([ol, ul], axis=-1) * 1000.  # Mbps times 1 ms -> bits


def arbitrate(actions, masks, queue_counts, pending_bits, estimated_bits, priority, variant):
    """Pure allocator: no access to trace, physical truth, future, or RNG draws."""
    if variant not in VARIANTS:
        raise ValueError('unknown contention variant')
    n, m = estimated_bits.shape[:2]
    decoded = [decode_action(int(a), m) for a in actions]
    active = np.array([a.channel >= 0 and queue_counts[v] > 0 for v, a in enumerate(decoded)])
    channels = np.array([a.channel if active[v] else -1 for v, a in enumerate(decoded)])
    mode_indices = np.array([0 if a.mode == 'overlay' else 1 for a in decoded])
    scores = queue_counts[:, None, None] * np.minimum(estimated_bits, pending_bits[:, None, None])
    grants = np.zeros(n, bool)
    contenders = np.bincount(channels[active], minlength=m)
    for c in np.flatnonzero(contenders):
        users = np.flatnonzero(active & (channels == c))
        if variant == 'A_random':
            winner = users[np.argmin(priority[users, c])]
        else:
            winner = min(users, key=lambda v: (-float(scores[v, c, mode_indices[v]]),
                                               float(priority[v, c]), int(v)))
        grants[winner] = True
    initial_grants = grants.copy()
    if variant == 'C_reassign':
        occupied = set(channels[grants].tolist())
        edges = []
        for v in np.flatnonzero(active & ~grants):
            mode = decoded[v].mode
            for c in range(m):
                action = encode_action(c, mode, m)
                score = float(scores[v, c, mode_indices[v]])
                if c not in occupied and masks[v, action] and score > 0:
                    edges.append((-score, float(priority[v, c]), int(v), c))
        for _, _, v, c in sorted(edges):
            if not grants[v] and c not in occupied:
                channels[v] = c
                grants[v] = True
                occupied.add(c)
    final_actions = np.array(actions, dtype=int, copy=True)
    for v in np.flatnonzero(active):
        final_actions[v] = encode_action(int(channels[v]), decoded[v].mode, m)
        if not masks[v, final_actions[v]]:
            raise AssertionError('allocator supplied an infeasible action')
    if len(set(channels[grants])) != int(grants.sum()):
        raise AssertionError('more than one transmitter on a channel')
    return dict(active=active, grants=grants, initial_grants=initial_grants,
                channels=channels, modes=np.array([a.mode for a in decoded]),
                final_actions=final_actions, contenders=contenders, scores=scores,
                estimated_bits=estimated_bits, mode_indices=mode_indices)


class ContentionEnv(RobustnessEnv):
    def __init__(self, trace, config, bundle, score_start, variant, bandwidth):
        super().__init__(trace, config, bundle, score_start)
        self.variant = variant
        self.bandwidth = np.asarray(bandwidth)
        if self.minimum_dwell_slots or self.switch_blackout_slots:
            raise ValueError('this diagnostic requires the original zero switching timers')

    def allocation(self, actions):
        masks = np.stack([i['action_mask'] for i in self.agent_infos()])
        if np.shape(actions) != (self.trace.num_vehicles,) or any(
                not masks[v, a] for v, a in enumerate(actions)):
            raise ValueError('infeasible policy request')
        estimated = estimate_bits(self._observations(), self.trace.transmit_power_cap_mw[self.t],
            self.bandwidth, self.config['current_cqi_reference_mbps'],
            self.config['underlay_power']['p_max_mw'],
            self.config['underlay_power']['service_power_ceiling_fraction'])
        counts = np.array([len(q) for q in self.queues])
        pending = np.array([sum(p[0] for p in q) for q in self.queues])
        plan = arbitrate(actions, masks, counts, pending, estimated,
                         self.trace.contention_priority[self.t], self.variant)
        plan.update(masks=masks, pre_queue=counts, pre_hol=self._hol_ages())
        return plan

    def step(self, actions):
        plan = self.allocation(actions)
        # A runs the unchanged parent step, with full trajectory replay checked.
        output = super().step(actions) if self.variant == 'A_random' else self._execute(plan)
        record = output[3]
        np.testing.assert_array_equal(record['transmitted'], plan['grants'])
        final_actions = plan['final_actions']
        final_channels = record['selected_channels']
        empty_usable = 0
        for c in range(self.trace.num_channels):
            if np.any(plan['grants'] & (plan['channels'] == c)):
                continue
            if any(plan['masks'][v, encode_action(c, plan['modes'][v], self.trace.num_channels)]
                   for v in np.flatnonzero(plan['active'] & ~plan['grants'])):
                empty_usable += 1
        record.update(policy_actions=np.array(actions, copy=True), executed_actions=final_actions,
            original_contenders=plan['contenders'], initial_grants=plan['initial_grants'],
            reassigned=plan['grants'] & ~plan['initial_grants'],
            empty_usable_channel_count=empty_usable, pre_queue=plan['pre_queue'], pre_hol=plan['pre_hol'],
            predicted_grant_bits=np.array([plan['estimated_bits'][v, final_channels[v], plan['mode_indices'][v]]
                if plan['grants'][v] else 0. for v in range(self.trace.num_vehicles)]))
        return output

    def _execute(self, plan):
        """Same physical execution/queue/reward equations as PhysicalAccessEnv.step.

        Only grant/channel selection differs. Previous load counts original
        policy requests, so a reassignment is not counted as a new contention round.
        """
        t = self.t; n = self.trace.num_vehicles; m = self.trace.num_channels
        active, transmitted = plan['active'], plan['grants']
        channels, modes = plan['channels'], plan['modes']
        lost = active & ~transmitted
        power = np.zeros(n); served = np.zeros(n); completed = np.zeros(n, int); rates = np.zeros(n)
        interference = np.zeros(m); overlay_busy = np.zeros(n, bool); selected = np.full(n, np.nan)
        busy = self.trace.occupancy[t]
        maximum = self.config['underlay_power']['p_max_mw']
        ceiling = self.config['underlay_power']['service_power_ceiling_fraction']
        self.window_completed.fill(0)
        for v in np.flatnonzero(active):
            c = channels[v]; selected[v] = self.trace.fresh_dqi[t, c]; self.current_channels[v] = c
            if not transmitted[v]:
                continue
            power[v] = maximum if modes[v] == 'overlay' else min(self.trace.transmit_power_cap_mw[t, v, c], ceiling * maximum)
            interference[c] += power[v] * self.trace.su_pu_gain_true[t, v, c]
            overlay_busy[v] = modes[v] == 'overlay' and busy[c]
            rates[v] = self.physical_rate(t, v, c, power[v], busy[c], modes[v])
            served[v] = self._serve_queue(v, rates[v] * 1000, completed)
        violation = busy & (interference > self.trace.pu_threshold_mw[t])
        ul = (modes == 'underlay') & transmitted
        access = overlay_busy | np.array([ul[v] and violation[channels[v]] for v in range(n)])
        reward = self._physical_reward(served, lost, access, selected)
        ul_channels = np.zeros(m, bool); ol_channels = np.zeros(m, bool)
        for v in np.flatnonzero(transmitted):
            (ul_channels if ul[v] else ol_channels)[channels[v]] = True
        record = dict(t=t, served_bits=served, packet_generated=self._arrivals_this_slot.copy(),
            packet_dropped=self._drops_this_slot.copy(), packet_completed=completed,
            window_arrival_completed=self.window_completed.copy(), transmitted=transmitted.copy(), attempted=active.copy(),
            contention_lost=lost, pu_access_violation=access, pu_violation_per_channel=violation,
            pu_busy_channels=busy.copy(), actual_interference_mw=interference, transmit_power_mw=power,
            queue_lengths=np.array([len(q) for q in self.queues]), mean_reward=float(np.mean(reward)),
            underlay_transmitted=ul, overlay_transmitted=transmitted & (modes == 'overlay'),
            vt_throughput_per_vehicle=rates, selected_channels=channels.copy(), selected_modes=modes.copy(),
            underlay_attempted=active & (modes == 'underlay'), ul_channel=ul_channels, ol_channel=ol_channels,
            potential_interference_violation=interference > self.trace.pu_threshold_mw[t],
            interference_ratio=interference / self.trace.pu_threshold_mw[t])
        self.previous_channel_load = plan['contenders'] / max(n, 1)
        self._advance_switch_timers(); self.t += 1
        done = self.t >= self.trace.slots
        if not done:
            self._apply_arrivals(self.t)
        else:
            self._arrivals_this_slot.fill(0); self._drops_this_slot.fill(0)
        return self._observations(), reward, done, record


def make_env(base, trace, bundle, variant, warmup):
    config = environment_config(base['formal']['entry'], False, base['prepared']['references']['raw_link_q95'])
    config['action_mask_thresholds'].update(underlay_power_cap_min=.2, overlay_theta_min=.5, underlay_theta_min=None)
    bandwidth = np.resize(base['formal']['entry']['physics']['bandwidth_mhz'], trace.num_channels)
    return ContentionEnv(trace, config, bundle, warmup, variant, bandwidth)


class ContentionMetrics(PowerMaskMetrics):
    def __init__(self):
        super().__init__()
        self.grants = dict(requested_channel_slots=0, initial_grants=0, reassigned_grants=0,
            empty_usable_channel_slots=0, predicted_grant_bits_sum=0., absolute_prediction_error_bits=0.,
            pre_hol_sum=0., pre_hol_backlog_count=0, underlay_attempted_count=0)
        self.vehicle = {k: np.zeros(10) for k in ['served_bits', 'arrivals', 'drops', 'queue_sum', 'attempts', 'grants', 'hol_sum']}

    def add(self, env, observations, infos, actions, reward, record, pre_backlog):
        super().add(env, observations, infos, actions, reward, record, pre_backlog)
        c = self.grants
        c['requested_channel_slots'] += int((record['original_contenders'] > 0).sum())
        c['initial_grants'] += int(record['initial_grants'].sum())
        c['reassigned_grants'] += int(record['reassigned'].sum())
        c['empty_usable_channel_slots'] += int(record['empty_usable_channel_count'])
        c['predicted_grant_bits_sum'] += float(record['predicted_grant_bits'].sum())
        c['absolute_prediction_error_bits'] += float(np.abs(record['predicted_grant_bits'] - record['served_bits']).sum())
        c['pre_hol_sum'] += float(record['pre_hol'][pre_backlog].sum())
        c['pre_hol_backlog_count'] += int(pre_backlog.sum())
        c['underlay_attempted_count'] += int(record['underlay_attempted'].sum())
        for name, field in [('served_bits', 'served_bits'), ('arrivals', 'packet_generated'), ('drops', 'packet_dropped'),
                            ('queue_sum', 'queue_lengths'), ('attempts', 'attempted'), ('grants', 'transmitted'), ('hol_sum', 'pre_hol')]:
            self.vehicle[name] += record[field]

    def metrics(self):
        result = super().metrics(); result.update(self.grants)
        served = self.vehicle['served_bits']; seconds = self.slots * .001
        gp = served / seconds / 1e6
        result.update(requests_per_slot=result['attempted_count']/self.slots,
            grants_per_slot=result['transmission_count']/self.slots,
            requested_channels_per_slot=result['requested_channel_slots']/self.slots,
            reassigned_grants_per_slot=result['reassigned_grants']/self.slots,
            empty_usable_channels_per_slot=result['empty_usable_channel_slots']/self.slots,
            mean_backlogged_hol_age_slots=rate(result['pre_hol_sum'], result['pre_hol_backlog_count']),
            jain_goodput_fairness=float(gp.sum()**2/(10*np.square(gp).sum())) if np.any(gp) else None,
            min_vehicle_goodput_mbps=float(gp.min()),
            service_prediction_mae_bits_per_grant=rate(result['absolute_prediction_error_bits'], result['transmission_count']),
            per_vehicle_goodput_mbps=gp.tolist(),
            per_vehicle_plr=[rate(d, a) for d, a in zip(self.vehicle['drops'], self.vehicle['arrivals'])],
            per_vehicle_counters={k: v.tolist() for k, v in self.vehicle.items()})
        return result
