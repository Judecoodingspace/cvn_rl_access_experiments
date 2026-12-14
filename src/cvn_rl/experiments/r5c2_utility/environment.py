import numpy as np
from cvn_rl.experiments.r5c2_v2.environment import STATE, PhysicalAccessEnv, environment_config
from cvn_rl.experiments.r5c2_training_diagnostics.instrumentation import Behavior


def field_slices(channels=10):
    widths = {k:channels for k in ('fresh_dqi','theta','current_cqi','current_channel',
                                   'previous_channel_load','power_cap','dqi_age')}
    result={}; offset=0
    for k in STATE:
        width=widths.get(k,1); result[k]=slice(offset,offset+width); offset+=width
    return result,offset


class UtilityEnv(PhysicalAccessEnv):
    def __init__(self,trace,entry,bundle,group,reference,score_start=0):
        if group not in ('P','F','N','O'): raise ValueError('unknown control group')
        self.utility_group=group
        super().__init__(trace,environment_config(entry,group=='P',reference),bundle,score_start)

    def _observations(self):
        obs=super()._observations()
        slices,width=field_slices(self.trace.num_channels)
        if obs.shape[1]!=width: raise ValueError('state field layout changed')
        if self.utility_group=='N':
            obs=obs.copy(); obs[:,slices['fresh_dqi']]=.5
        return obs


class UtilityBehavior(Behavior):
    def __init__(self):
        super().__init__()
        self.per_vt={k:np.zeros(10) for k in ('served_bits','generated','dropped','completed','queue')}
        for mode in ('overlay','underlay'):
            for key in ('served_bits','power_mw_sum','power_cap_mw_sum','effective_limit_mw_sum','pu_active_tx','pu_active_violation'):
                self.counters[f'{mode}_{key}']=0.

    def add(self,env,observations,infos,actions,reward,record,pre_backlog):
        super().add(env,observations,infos,actions,reward,record,pre_backlog)
        for k,field in [('served_bits','served_bits'),('generated','packet_generated'),('dropped','packet_dropped'),
                        ('completed','packet_completed'),('queue','queue_lengths')]:
            self.per_vt[k]+=np.asarray(record[field])
        t=record['t']; e=env.config['underlay_power']
        for mode in ('overlay','underlay'):
            tx=np.asarray(record[f'{mode}_transmitted']); ids=np.flatnonzero(tx)
            self.counters[f'{mode}_served_bits']+=float(np.sum(record['served_bits'][tx]))
            self.counters[f'{mode}_power_mw_sum']+=float(np.sum(record['transmit_power_mw'][tx]))
            if not len(ids): continue
            ch=env.current_channels[ids]
            cap=env.bundle.arrays['cap_mw'][t,ids,ch] if mode=='underlay' else np.full(len(ids),e['p_max_mw'])
            limit=np.minimum(cap,e['service_power_ceiling_fraction']*e['p_max_mw']) if mode=='underlay' else cap
            self.counters[f'{mode}_power_cap_mw_sum']+=float(cap.sum())
            self.counters[f'{mode}_effective_limit_mw_sum']+=float(limit.sum())
            active=env.trace.occupancy[t,ch]
            self.counters[f'{mode}_pu_active_tx']+=int(active.sum())
            self.counters[f'{mode}_pu_active_violation']+=int(np.sum(active & record['pu_violation_per_channel'][ch]))

    def metrics(self):
        x=super().metrics()
        x['per_vt_goodput_values_mbps']=(self.per_vt['served_bits']/(self.slots*.001)/1e6).tolist()
        x['per_vt_plr']=(self.per_vt['dropped']/np.maximum(self.per_vt['generated'],1)).tolist()
        x['per_vt_generated_packets']=self.per_vt['generated'].astype(int).tolist()
        x['per_vt_dropped_packets']=self.per_vt['dropped'].astype(int).tolist()
        x['per_vt_mean_queue_packets']=(self.per_vt['queue']/self.slots).tolist()
        for mode in ('overlay','underlay'):
            n=max(x[f'{mode}_transmissions'],1)
            x[f'{mode}_mean_power_mw']=x[f'{mode}_power_mw_sum']/n
            x[f'{mode}_mean_power_cap_mw']=x[f'{mode}_power_cap_mw_sum']/n
            x[f'{mode}_mean_effective_limit_mw']=x[f'{mode}_effective_limit_mw_sum']/n
            x[f'{mode}_pu_active_violation_rate']=x[f'{mode}_pu_active_violation']/max(x[f'{mode}_pu_active_tx'],1)
        return x
