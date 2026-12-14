"""Observe the original DDQN update without additional replay or RNG draws."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from cvn_rl.agents.shared_multi import SharedDQNAgent
from cvn_rl.agents.torch_agents import ReplayBuffer


class RecordingReplay(ReplayBuffer):
    def sample(self, batch_size):
        batch = super().sample(batch_size)
        self.last_batch = batch
        return batch


class DiagnosticAgent(SharedDQNAgent):
    def __init__(self, name, num_channels, num_vehicles, seed, **settings):
        super().__init__(name, num_channels, num_vehicles, seed, double_q=True, esn=True, **settings)
        self.replay = RecordingReplay(self.replay.capacity, self.rng)
        self.update_count = 0
        self.last_update = None
        self.capture = False
        self.handles = []

    def _ensure_initialized(self, observations):
        new = self.q_net is None
        super()._ensure_initialized(observations)
        if new:
            def online_hook(module, inputs, output):
                if self.capture:
                    self.online_outputs.append(output.detach().clone())

            def target_hook(module, inputs, output):
                if self.capture:
                    self.target_output = output.detach().clone()

            def gradient_hook(gradient):
                if self.capture:
                    self.gradient_squared += float(gradient.detach().double().square().sum().item())
                return None

            self.handles.extend([self.q_net.register_forward_hook(online_hook),
                                 self.target_net.register_forward_hook(target_hook)])
            self.handles.extend(p.register_hook(gradient_hook) for p in self.q_net.parameters())

    def _update_network(self):
        self.online_outputs = []
        self.target_output = None
        self.gradient_squared = 0.
        self.capture = True
        try:
            # The original update performs exactly one replay sample and optimizer step.
            super()._update_network()
        finally:
            self.capture = False
        batch = self.replay.last_batch
        device = self.device
        actions = torch.tensor([x.action for x in batch], device=device)
        masks = torch.tensor(np.stack([x.next_action_mask for x in batch]), device=device)
        q = self.online_outputs[0].gather(1, actions[:, None]).squeeze(1)
        next_actions = self.online_outputs[1].masked_fill(~masks, -1e9).argmax(1)
        target_next = self.target_output.gather(1, next_actions[:, None]).squeeze(1)
        rewards = torch.tensor([x.reward for x in batch], dtype=torch.float32, device=device)
        dones = torch.tensor([x.done for x in batch], dtype=torch.float32, device=device)
        target = rewards + self.gamma * (1 - dones) * target_next
        gradient_norm = self.gradient_squared ** .5
        self.update_count += 1
        self.last_update = dict(learning_step=self.env_steps, update_count=self.update_count,
                               td_loss=float(F.smooth_l1_loss(q, target).item()), q_mean=float(q.mean().item()),
                               q_abs_max=float(q.abs().max().item()), target_mean=float(target.mean().item()),
                               target_abs_max=float(target.abs().max().item()),
                               gradient_norm_before_clip=gradient_norm, gradient_clipped=int(gradient_norm > 5.),
                               epsilon=float(self._epsilon()))

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles = []


class Behavior:
    """Accumulate counters using the pre-action queue and feasibility state."""
    def __init__(self):
        self.slots = 0
        self.counters = dict(served_bits=0., generated_packets=0, dropped_packets=0,
                             completed_packets=0, completed_scored_arrivals=0, pu_access_count=0,
                             transmission_count=0, pu_interference_count=0, busy_channel_slots=0,
                             attempted_count=0, contention_lost_count=0, forced_no_access=0,
                             voluntary_no_access=0, empty_queue_no_access=0, backlog_decisions=0,
                             feasible_backlog_decisions=0, queue_sum=0., reward_sum=0.,
                             reward_service_sum=0., reward_drop_sum=0., reward_contention_sum=0.,
                             reward_pu_sum=0., reward_queue_sum=0., reward_unclipped_sum=0.,
                             reward_clip_count=0, overlay_transmissions=0, underlay_transmissions=0,
                             cqi_clip_count=0, cqi_elements=0, dqi_sum=0., dqi_square_sum=0.,
                             dqi_elements=0, dqi_available_sum=0., power_feasible_sum=0)
        self.histogram = np.zeros(21, dtype=np.int64)
        self.channel_histogram = np.zeros(10, dtype=np.int64)

    def add(self, env, observations, infos, actions, reward, record, pre_backlog):
        c = self.counters
        self.slots += 1
        field_map = dict(served_bits='served_bits', generated_packets='packet_generated',
                         dropped_packets='packet_dropped', completed_packets='packet_completed',
                         completed_scored_arrivals='window_arrival_completed', pu_access_count='pu_access_violation',
                         transmission_count='transmitted', pu_interference_count='pu_violation_per_channel',
                         busy_channel_slots='pu_busy_channels', attempted_count='attempted',
                         contention_lost_count='contention_lost', overlay_transmissions='overlay_transmitted',
                         underlay_transmissions='underlay_transmitted')
        for key, field in field_map.items():
            c[key] += float(np.sum(record[field]))
        feasible = np.stack([item['action_mask'] for item in infos])[:, 1:].any(1)
        idle = actions == 0
        c['forced_no_access'] += int((idle & pre_backlog & ~feasible).sum())
        c['voluntary_no_access'] += int((idle & pre_backlog & feasible).sum())
        c['empty_queue_no_access'] += int((idle & ~pre_backlog).sum())
        c['backlog_decisions'] += int(pre_backlog.sum())
        c['feasible_backlog_decisions'] += int((pre_backlog & feasible).sum())
        self.histogram += np.bincount(actions, minlength=21)
        active_actions = actions[record['attempted']]
        if len(active_actions):
            self.channel_histogram += np.bincount((active_actions - 1) // 2, minlength=10)
        # Reconstruct the unchanged physical reward, including the final-slot queue state.
        queue = np.array(record['queue_lengths']) / env.queue_capacity
        service = np.asarray(record['served_bits']) / env.packet_size_bits
        drop = -np.asarray(record['packet_dropped'], float)
        contention = -.25 * np.asarray(record['contention_lost'], float)
        pu = -2 * np.asarray(record['pu_access_violation'], float)
        queue_component = -.05 * queue
        unclip = service + drop + contention + pu + queue_component
        if not np.allclose(reward, np.clip(unclip, -3, 2), rtol=1e-10, atol=1e-10):
            raise AssertionError('reward reconstruction must match physical reward')
        for name, value in [('service', service), ('drop', drop), ('contention', contention),
                            ('pu', pu), ('queue', queue_component), ('unclipped', unclip)]:
            c[f'reward_{name}_sum'] += float(value.sum())
        c['reward_clip_count'] += int(((unclip < -3) | (unclip > 2)).sum())
        c['queue_sum'] += float(np.sum(record['queue_lengths']))
        c['reward_sum'] += float(np.sum(reward))
        cqi, dqi = observations[:, 20:30], observations[:, :10]
        c['cqi_clip_count'] += int((cqi >= 1).sum())
        c['cqi_elements'] += cqi.size
        c['dqi_sum'] += float(dqi.sum())
        c['dqi_square_sum'] += float((dqi ** 2).sum())
        c['dqi_elements'] += dqi.size
        # Feature availability is counted from causal source timestamps, not prediction magnitudes.
        t = int(record['t'])
        c['dqi_available_sum'] += float(env.use_dqi and np.any(env.trace.dqi_source_slot[t] >= 0))
        c['power_feasible_sum'] += int((env.trace.power_cap[t] > .2).sum())

    def metrics(self):
        c, slots = self.counters, self.slots
        if slots <= 0:
            raise ValueError('no scored slots')
        decisions = slots * 10
        channels = slots * 10
        result = {k: int(v) if float(v).is_integer() and k != 'served_bits' else float(v)
                  for k, v in c.items()}
        result.update(scored_slots=slots, goodput_mbps=c['served_bits'] / (slots * .001) / 1e6,
                      per_vt_goodput_mbps=c['served_bits'] / (slots * .001) / 1e7,
                      plr=c['dropped_packets'] / max(c['generated_packets'], 1),
                      pu_access_rate=c['pu_access_count'] / max(c['transmission_count'], 1),
                      pu_interference_rate=c['pu_interference_count'] / channels,
                      pu_active_interference_rate=c['pu_interference_count'] / max(c['busy_channel_slots'], 1),
                      channel_slots=channels, mean_reward=c['reward_sum'] / decisions,
                      mean_queue_packets_per_vt=c['queue_sum'] / decisions,
                      voluntary_idle_rate=c['voluntary_no_access'] / max(c['feasible_backlog_decisions'], 1),
                      forced_idle_rate=c['forced_no_access'] / max(c['backlog_decisions'], 1),
                      cqi_clip_fraction=c['cqi_clip_count'] / max(c['cqi_elements'], 1),
                      dqi_mean=c['dqi_sum'] / max(c['dqi_elements'], 1),
                      dqi_variance=max(c['dqi_square_sum'] / max(c['dqi_elements'], 1)
                                       - (c['dqi_sum'] / max(c['dqi_elements'], 1)) ** 2, 0.),
                      dqi_available_fraction=c['dqi_available_sum'] / slots,
                      underlay_feasible_fraction=c['power_feasible_sum'] / (slots * 100),
                      gradient_clip_denominator='updates (in separate update log)',
                      reward_clip_fraction=c['reward_clip_count'] / decisions,
                      action_counts=self.histogram.tolist(), channel_attempt_counts=self.channel_histogram.tolist())
        return result
