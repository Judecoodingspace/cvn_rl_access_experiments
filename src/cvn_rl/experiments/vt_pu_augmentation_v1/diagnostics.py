"""Passive post-decision accounting; diagnostic truth never enters decisions."""
import numpy as np

from cvn_rl.experiments.vt_pu_service_training_v1.environment import ServiceEnv, ServiceMetrics
from cvn_rl.experiments.r5c2_v2.environment import environment_config
from cvn_rl.simulation.revision_physics import rate_mbps

COUNTERS = ['backlogged_slots','full_queue_slots','no_feasible_slots','voluntary_idle_slots',
    'contention_lost_slots','OL_grants','UL_grants','OL_served_bits','UL_served_bits',
    'OL_feasible_slots','UL_feasible_slots','oracle_best_bits','idle_opportunity_gap_bits',
    'contention_opportunity_gap_bits','grant_opportunity_gap_bits','distance_to_bs_sum_m',
    'low_oracle_service_slots']


def postdecision_diagnosis(bundle, trace, config, record, plan, pending, bandwidth):
    """Each vehicle's independent clairvoyant opportunity; not a joint scheduler bound.

    Current truth is used only after execution to attribute gaps. The oracle honors
    the actual pre-action masks and pending bits, but ignores channel exclusivity
    between vehicles. Its summed bits must never be claimed as achievable goodput.
    """
    t=record['t'];a=bundle.arrays;n=trace.num_vehicles
    maximum=config['underlay_power']['p_max_mw']
    power=np.minimum(trace.transmit_power_cap_mw[t],
                     maximum*config['underlay_power']['service_power_ceiling_fraction'])
    busy=trace.occupancy[t][None,:]
    ol=rate_mbps(a['gain_bs_true'][t],maximum,a['bandwidth_mhz'][t],a['noise_mw'][t])
    ol=np.where(busy,0.,ol)
    ul=rate_mbps(a['gain_bs_true'][t],power,a['bandwidth_mhz'][t],a['noise_mw'][t],
                 np.where(busy,a['pu_to_vt_interference_mw'][t],0.))
    rates=np.stack([ol,ul],axis=-1)*1000
    feasible=np.stack([plan['masks'][:,1::2],plan['masks'][:,2::2]],axis=-1)
    best=np.minimum(np.where(feasible,rates,0.).max(axis=(1,2)),pending)
    grants=record['transmitted'];backlog=plan['pre_queue']>0
    chosen=np.zeros(n)
    for v in np.flatnonzero(grants):
        c=record['selected_channels'][v];mode=1 if record['underlay_transmitted'][v] else 0
        chosen[v]=min(pending[v],rates[v,c,mode])
    np.testing.assert_allclose(chosen,record['served_bits'],rtol=1e-10,atol=1e-4)
    idle=backlog & ~plan['active'];lost=record['contention_lost']
    gap=np.maximum(best-record['served_bits'],0.)
    idle_gap=gap*idle;lost_gap=gap*lost;grant_gap=gap*grants
    np.testing.assert_allclose(idle_gap+lost_gap+grant_gap,gap,rtol=0,atol=1e-5)
    feasible_any=plan['masks'][:,1:].any(axis=1)
    # UMi experiment BS location is [0,0,10] in the inherited physical protocol.
    distance=np.linalg.norm(a['position_m'][t]-np.array([0.,0.,10.]),axis=1)
    return dict(backlogged_slots=backlog.astype(int),full_queue_slots=(plan['pre_queue']>=10).astype(int),
        no_feasible_slots=(backlog&~feasible_any).astype(int),
        voluntary_idle_slots=(idle&feasible_any).astype(int),contention_lost_slots=lost.astype(int),
        OL_grants=record['overlay_transmitted'].astype(int),UL_grants=record['underlay_transmitted'].astype(int),
        OL_served_bits=record['served_bits']*record['overlay_transmitted'],
        UL_served_bits=record['served_bits']*record['underlay_transmitted'],
        OL_feasible_slots=plan['masks'][:,1::2].any(axis=1).astype(int),
        UL_feasible_slots=plan['masks'][:,2::2].any(axis=1).astype(int),
        oracle_best_bits=best,idle_opportunity_gap_bits=idle_gap,
        contention_opportunity_gap_bits=lost_gap,grant_opportunity_gap_bits=grant_gap,
        distance_to_bs_sum_m=distance,low_oracle_service_slots=(backlog&(best<3200)).astype(int))


class DiagnosticEnv(ServiceEnv):
    def allocation(self, actions):
        plan=super().allocation(actions)
        self.diagnostic_plan=plan
        return plan

    def step(self,actions):
        pending=np.array([sum(p[0] for p in q) for q in self.queues])
        output=super().step(actions)
        output[3]['passive_vehicle_diagnosis']=postdecision_diagnosis(self.bundle,self.trace,self.config,
            output[3],self.diagnostic_plan,pending,self.bandwidth)
        return output


def make_env(base,tr,bundle,parameters,margins,warmup):
    cfg=environment_config(base['formal']['entry'],False,base['prepared']['references']['raw_link_q95'])
    cfg['action_mask_thresholds'].update(underlay_power_cap_min=0.,overlay_theta_min=.5,underlay_theta_min=None)
    bandwidth=np.resize(base['formal']['entry']['physics']['bandwidth_mhz'],tr.num_channels)
    return DiagnosticEnv(tr,cfg,bundle,warmup,bandwidth,parameters,margins,'service_3200b',3200.)


class DiagnosticMetrics(ServiceMetrics):
    def __init__(self):
        super().__init__()
        self.passive={key:np.zeros(10) for key in COUNTERS}

    def add(self,env,observations,infos,actions,reward,record,pre_backlog):
        super().add(env,observations,infos,actions,reward,record,pre_backlog)
        for key in COUNTERS:self.passive[key]+=record['passive_vehicle_diagnosis'][key]

    def metrics(self):
        r=super().metrics()
        residual=self.passive['oracle_best_bits']-self.vehicle['served_bits']-sum(
            self.passive[k] for k in ['idle_opportunity_gap_bits','contention_opportunity_gap_bits','grant_opportunity_gap_bits'])
        np.testing.assert_allclose(residual,0,rtol=0,atol=1e-3)
        r['passive_vehicle_counters']={k:v.tolist() for k,v in self.passive.items()}
        r['passive_gap_ledger_max_abs_residual']=float(np.abs(residual).max())
        r['oracle_scope']='post-decision per-vehicle current-truth diagnostic, ignores inter-vehicle exclusivity; not achievable service'
        return r
