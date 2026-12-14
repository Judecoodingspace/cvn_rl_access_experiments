"""Keep the verified C allocator and execution, add explicit external protection."""
from dataclasses import replace
import numpy as np

from cvn_rl.experiments.r5c2_v2.environment import environment_config
from cvn_rl.experiments.vt_pu_contention_pilot_v1.environment import ContentionEnv, ContentionMetrics
from cvn_rl.experiments.vt_pu_robustness_v1.metrics import rate
from .protection import VARIANTS, review_masks


class ProtectionEnv(ContentionEnv):
    def __init__(self, trace, config, bundle, score_start, bandwidth, variant, calibration, margins):
        if variant not in VARIANTS:
            raise ValueError('unknown protection condition')
        # MultiVehicleAccessEnv owns protection_variant for mask-layer semantics.
        self.joint_protection_variant = variant
        self.calibration = calibration
        self.margins = margins
        self.last_review = None
        super().__init__(trace, config, bundle, score_start, 'C_reassign', bandwidth)

    def agent_infos(self):
        infos = super().agent_infos()
        if self.joint_protection_variant in ['C1_ol_review', 'C3_combined']:
            original = np.stack([i['action_mask'] for i in infos])
            t = min(self.t, self.trace.slots-1)
            masks, review = review_masks(original, np.array([bool(q) for q in self.queues]),
                                         self.trace.theta[t], self.calibration)
            self.last_review = review
            for v, info in enumerate(infos):
                info['action_mask'] = masks[v]
        return infos

    def step(self, actions):
        t = self.t
        output = super().step(actions)
        record = output[3]
        record['protection_margin'] = float(self.margins[t])
        if self.joint_protection_variant in ['C1_ol_review', 'C3_combined']:
            r = self.last_review
            record['ol_review'] = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in r.items()}
        return output


def make_env(base, trace, bundle, variant, calibration, margins, warmup):
    cfg = environment_config(base['formal']['entry'], False, base['prepared']['references']['raw_link_q95'])
    cfg['action_mask_thresholds'].update(underlay_power_cap_min=.2, overlay_theta_min=.5, underlay_theta_min=None)
    bandwidth = np.resize(base['formal']['entry']['physics']['bandwidth_mhz'], trace.num_channels)
    return ProtectionEnv(trace, cfg, bundle, warmup, bandwidth, variant, calibration, margins)


def trace_with_cap(trace, bundle):
    return replace(trace, power_cap=bundle.arrays['power_cap'][:trace.slots],
                   transmit_power_cap_mw=bundle.arrays['cap_mw'][:trace.slots])


class ProtectionMetrics(ContentionMetrics):
    def __init__(self):
        super().__init__()
        self.reviewed = dict(review_raw_ol_candidates=0, review_kept_ol_candidates=0,
            review_report_count=0, reviewed_channel_slots=0, accepted_review_channel_slots=0,
            accepted_review_busy_channel_slots=0, ol_selected_posterior_sum=0., ol_reviewed_transmissions=0,
            margin_slot_sum=0., margin_ul_sum=0.)
        self.margin_min = float('inf'); self.margin_max = 0.

    def add(self, env, observations, infos, actions, reward, record, pre_backlog):
        super().add(env, observations, infos, actions, reward, record, pre_backlog)
        c = self.reviewed; margin = record['protection_margin']
        c['margin_slot_sum'] += margin
        c['margin_ul_sum'] += margin*int(record['underlay_transmitted'].sum())
        self.margin_min=min(self.margin_min,margin);self.margin_max=max(self.margin_max,margin)
        if 'ol_review' in record:
            r = record['ol_review']
            c['review_raw_ol_candidates'] += r['raw_backlogged_ol_candidates']
            c['review_kept_ol_candidates'] += r['reviewed_backlogged_ol_candidates']
            c['review_report_count'] += int(r['valid_reports'].sum())
            c['reviewed_channel_slots'] += int((r['valid_reports']>0).sum())
            c['accepted_review_channel_slots'] += int(r['accepted_channels'].sum())
            c['accepted_review_busy_channel_slots'] += int((r['accepted_channels']&record['pu_busy_channels']).sum())
            ol = record['ol_channel']
            c['ol_selected_posterior_sum'] += float(r['posterior'][ol].sum())
            c['ol_reviewed_transmissions'] += int(ol.sum())

    def metrics(self):
        r = super().metrics();r.update(self.reviewed)
        c=self.reviewed
        r.update(mean_margin=c['margin_slot_sum']/self.slots, min_margin=self.margin_min,max_margin=self.margin_max,
            mean_ul_selected_margin=rate(c['margin_ul_sum'],r['underlay_transmissions']),
            reviewed_ol_candidate_retention=rate(c['review_kept_ol_candidates'],c['review_raw_ol_candidates']),
            reports_per_review_channel=rate(c['review_report_count'],c['reviewed_channel_slots']),
            selected_ol_mean_busy_posterior=rate(c['ol_selected_posterior_sum'],c['ol_reviewed_transmissions']),
            reviewed_channel_busy_rate=rate(c['accepted_review_busy_channel_slots'],c['accepted_review_channel_slots']))
        return r
