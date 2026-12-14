import hashlib
import time
import numpy as np

from cvn_rl.experiments.vt_pu_service_training_v1.environment import ServiceMetrics
from .controllers import frozen, checkpoint, restore, Controller
from .protocol import save, load, progress


def collect(controller, env, slots, callback=None, parity=None):
    obs,infos=env._observations(),env.agent_infos()
    hashes=hashlib.sha256()
    for k in range(slots):
        if parity: parity(obs,infos)
        actions=controller.select(obs,infos)
        nxt,reward,done,record=env.step(actions)
        ni=env.agent_infos()
        controller.observe(actions,reward,nxt,done,ni)
        hashes.update(np.ascontiguousarray(actions).tobytes())
        obs,infos=nxt,ni
        if callback and (k+1)%500==0: callback(controller,env)
        if done and k+1!=slots: raise AssertionError('unexpected short episode')
    return dict(action_hash=hashes.hexdigest(),steps=slots,terminal=done,updates=controller.updates())


def evaluate(data, controller, case, warmup=500, callback=None, parity=None):
    b,tr,margins=case; started=time.perf_counter()
    env=data.env(b,tr,margins,warmup)
    before=controller.parameters_hash()
    counter=ServiceMetrics()
    hashes={k:hashlib.sha256() for k in ['actions','service','queue','reward','observations','masks']}
    executed=hashlib.sha256()
    with frozen(controller):
        obs,infos=env.reset(); controller.reset()
        for t in range(b.slots):
            if t==warmup:
                carry=sum(sum(p[1]<warmup for p in q) for q in env.queues)
                carry_bits=np.array([sum(p[0] for p in q if p[1]<warmup) for q in env.queues])
            if parity: parity(obs,infos)
            backlog=np.array([bool(q) for q in env.queues])
            actions=controller.select(obs,infos)
            nxt,reward,done,record=env.step(actions)
            for k,v in dict(actions=actions,service=record['served_bits'],queue=record['queue_lengths'],
                reward=reward,observations=obs,masks=np.stack([i['action_mask'] for i in infos])).items():
                hashes[k].update(np.ascontiguousarray(v).tobytes())
            executed.update(np.ascontiguousarray(record['executed_actions']).tobytes())
            if t>=warmup: counter.add(env,obs,infos,actions,reward,record,backlog)
            obs,infos=nxt,env.agent_infos()
            if callback and (t+1)%500==0: callback(t+1)
    if controller.parameters_hash()!=before: raise AssertionError('evaluation changed weights')
    r=counter.metrics(); carryout=sum(len(q) for q in env.queues)
    if r['generated_packets']+carry!=r['dropped_packets']+r['completed_packets']+carryout:
        raise AssertionError('packet ledger')
    pending=np.array([sum(p[0] for p in q) for q in env.queues]); v=counter.vehicle
    residual=v['arrivals']*32000+carry_bits-v['drops']*32000-v['served_bits']-pending
    np.testing.assert_allclose(residual,0,rtol=0,atol=1e-4)
    if r['ol_reviewed_transmissions']!=r['overlay_transmissions']:
        raise AssertionError('OL review bypassed')
    if r['selected_ol_mean_busy_posterior'] is not None and r['selected_ol_mean_busy_posterior']>.005+1e-12:
        raise AssertionError('OL posterior gate')
    seconds=r['scored_slots']*.001
    r.update(underlay_goodput_mbps=r['underlay_served_bits']/seconds/1e6,
        overlay_goodput_mbps=r['overlay_served_bits']/seconds/1e6,
        low_power_ul_goodput_mbps=r['low_power_ul_served_bits']/seconds/1e6,
        contention_loss_fraction=r['contention_lost_count']/r['attempted_count'] if r['attempted_count'] else None,
        worst_vehicle_plr=max((x for x in r['per_vehicle_plr'] if x is not None),default=None),
        carry_in_packets=carry,carry_out_packets=carryout,packet_bit_ledger_max_abs_residual=float(np.abs(residual).max()),
        behavior_hashes={k:h.hexdigest() for k,h in hashes.items()},executed_action_hash=executed.hexdigest(),
        evaluation_parameters_frozen=True,evaluation_runtime_restored=True,frozen_parameter_hash=before,
        exploration_epsilon=0.,physical_hash=b.physical_hash(),calibration_parameter_hash=data.parameters['parameter_hash'],
        wall_seconds=time.perf_counter()-started,warmup_slots=warmup,independent_confirmation=False,
        theta_brier=float(np.mean((tr.theta[warmup:]-~tr.occupancy[warmup:])**2)),
        dqi_mean_age_ms=float(np.mean(tr.dqi_age[warmup:])))
    return r


def train(ctx,data,method,seed):
    folder=ctx['root']/f'training/{method}_p{seed}'; marker=folder/'complete.json'
    if marker.exists():
        result=load(ctx,marker); finished,_=restore(ctx,folder/'final.pkl.gz')
        if (finished.method,finished.seed,finished.steps)!=(method,seed,30000): raise AssertionError('completed task identity')
        return result
    latest=folder/'latest.pkl.gz'
    if latest.exists():
        c,meta=restore(ctx,latest,resume=True)
    else:
        c=Controller(method,seed,ctx['contract']);meta={}
    if (c.method,c.seed)!=(method,seed): raise ValueError('resume task identity')
    if c.steps%5000: raise ValueError('formal resume must be at committed episode boundary')
    c.mode(False); started=time.perf_counter()
    start_steps=c.steps
    attempt=folder/'attempts'/f'{time.time_ns()}.json'
    save(ctx,attempt,dict(status='started',method=method,seed=seed,resume_at_steps=start_steps,
        crash_accounting='hard-kill work since the last500-slot progress log may be incomplete; scientific endpoint remains30k'))
    for e in range(c.steps//5000,6):
        case=data.training(894101+e);env=data.env(*case);env.reset();c.reset()
        def report(c,env):
            progress(ctx,'training',method=method,seed=seed,steps=c.steps,total_steps=30000,
                     episode=e+1,updates=c.updates())
            save(ctx,attempt,dict(status='running',method=method,seed=seed,resume_at_steps=start_steps,
                observed_steps=c.steps,observed_interactions_this_attempt=c.steps-start_steps,
                wall_seconds=time.perf_counter()-started,updates=c.updates()))
        row=collect(c,env,5000,report)
        save(ctx,folder/f'episode_{e+1}.json',{**row,'trace_seed':894101+e,'physical_hash':case[0].physical_hash()})
        checkpoint(ctx,latest,c,episode_completed=e+1)
    if c.steps!=30000 or not c.updates()['q_updates']: raise AssertionError('training budget/update')
    if c.is_dyna and (c.policy.blocks!=60 or c.policy.buffer): raise AssertionError('Dyna block accounting')
    checkpoint(ctx,folder/'final.pkl.gz',c,compact=True)
    result=save(ctx,marker,dict(method=method,seed=seed,steps=c.steps,updates=c.updates(),
        parameter_hash=c.parameters_hash(),wall_seconds_this_invocation=time.perf_counter()-started))
    save(ctx,attempt,dict(status='complete',method=method,seed=seed,resume_at_steps=start_steps,
        observed_steps=c.steps,observed_interactions_this_attempt=c.steps-start_steps,
        wall_seconds=time.perf_counter()-started,updates=c.updates()))
    return result
