"""Independent trajectories, physically unchanged T00 labels, causal windows."""
from types import SimpleNamespace
import numpy as np
from scipy.special import j0
from cvn_rl.simulation.revision_physics import umi_los, radial_speed, rate_mbps, dbm_to_mw
from cvn_rl.experiments.r5c2_v2.data import raw_features, target_values
from cvn_rl.simulation.dqi_labels import latency_constrained_goodput
from .protocol import ROOT, cfg, read, output, write, sha, array_hash

T,N,M = 5300,15,10
UPDATES = np.arange(200,5200,10)


def rng(seed, domain, *indices):
    return np.random.default_rng(np.random.SeedSequence([int(seed),domain,*indices]))


def physical(seed, condition):
    spec = read(ROOT/cfg()['sources']['physics'])['physics']
    tau = int(rng(seed,54004).integers(0,4481))*10
    if 'origin_stratum' in condition:
        lo,hi=cfg()['time_origin_strata_slots'][condition['origin_stratum']]
        tau=int(rng(seed,54004).integers(lo//10,hi//10+1))*10
    x0 = rng(seed,54010).uniform(-150,150,N)
    direction = np.where(np.arange(N)%2 == 0,1.,-1.)
    speed = np.full(T,float(condition.get('speed',60)))
    if 'schedule' in condition:
        speed[:] = condition['schedule'][0][1]
        for t,v in condition['schedule'][1:]:
            speed[200+t:] = v
    displacement = np.r_[0,np.cumsum(speed[:-1]/3.6*.001)]
    pos = np.zeros((T,N,3))
    pos[:,:,0] = x0[None,:] + direction[None,:]*(60/3.6*tau*.001+displacement[:,None])
    pos[:,:,1],pos[:,:,2] = 20,1.5
    vel = np.zeros_like(pos); vel[:,:,0] = speed[:,None]/3.6*direction
    delta = pos[:,:,None,:]-np.asarray(spec['bs_position_m'])[None,None,None,:]
    d2,d3 = np.linalg.norm(delta[...,:2],axis=-1),np.linalg.norm(delta,axis=-1)
    pl = np.broadcast_to(umi_los(d2,d3,spec['carrier_hz']),(T,N,M))
    radial = radial_speed(pos,vel,np.asarray(spec['bs_position_m']))
    alpha = j0(2*np.pi*np.abs(radial)*spec['carrier_hz']/3e8*.001)
    innovations = rng(seed,54011).normal(size=(T,N,M))
    scatter_rng = rng(seed,54012)
    z = (scatter_rng.normal(size=(T,N,M))+1j*scatter_rng.normal(size=(T,N,M)))/np.sqrt(2)
    shadow,scatter = np.empty_like(innovations),np.empty_like(z)
    shadow[0],scatter[0] = 4*innovations[0],z[0]
    for t in range(1,T):
        ash = np.exp(-np.linalg.norm(vel[t-1],axis=-1)*.001/10)[:,None]
        shadow[t] = ash*shadow[t-1]+np.sqrt(1-ash**2)*4*innovations[t]
        a = alpha[t,:,None]
        scatter[t] = a*scatter[t-1]+np.sqrt(np.maximum(1-a*a,0))*z[t]
    k = 10**.3
    fading = np.abs(np.sqrt(k/(k+1))+np.sqrt(1/(k+1))*scatter)**2
    gain = np.power(10.,-(pl+shadow)/10)*fading
    bw = np.broadcast_to(np.resize(np.asarray(spec['bandwidth_mhz']),M),(T,M)).copy()
    noise = dbm_to_mw(spec['thermal_noise_dbm_hz']+spec['receiver_noise_figure_db'])*bw*1e6
    rx = spec['p_ref_mw']*gain
    snr,rss = 10*np.log10(rx/noise[:,None,:]),10*np.log10(rx)
    rates = rate_mbps(gain,spec['p_ref_mw'],bw[:,None,:],noise[:,None,:])
    doppler = np.abs(radial)*spec['carrier_hz']/3e8
    rho = np.clip(1-doppler.max(axis=1)/(120/3.6*spec['carrier_hz']/3e8),0,1)
    rho = np.broadcast_to(rho[:,None],(T,M)).copy()
    bundle = SimpleNamespace(arrays=dict(report_mask=np.ones((T,N,M),bool),snr_db=snr,
                     rss_dbm=rss,bandwidth_mhz=bw,rho=rho,rate_mbps=rates))
    features = raw_features(bundle)
    ztarget = target_values(bundle,UPDATES-1,dict(delay_ms=5,qv=.1,qt=.1,horizon_ms=100))
    # Exactly the original float32 cast-before-division target convention.
    ztarget = ztarget.astype(np.float32)
    y = np.clip(ztarget/cfg()['dqi_reference_mbps'],0,1).astype(np.float32)
    shared = np.quantile(latency_constrained_goodput(rates,packet_size_bits=32000,delay_max_ms=5,delay_beta_ms=2),.1,axis=1,method='linear')
    # Causal persistence: same 100-ms quantile, ending at u-1 instead of starting at u.
    past_z = np.stack([np.quantile(shared[u-100:u],.1,axis=0,method='linear') for u in UPDATES])
    persistence = np.clip(past_z/cfg()['dqi_reference_mbps'],0,1).astype(np.float32)
    return dict(features=features,y=y,z=ztarget,persistence=persistence,speed=speed.astype(np.float32),
                rate_mbps=rates,
                rates_audit=rates[[0,199,200,299,5199,5299]].astype(np.float32)), dict(
        seed=seed,condition=condition,tau_slots=tau,x0=x0.tolist(),reference=cfg()['dqi_reference_mbps'],
        feature_hash=array_hash(features),target_hash=array_hash(y),rate_hash=array_hash(rates),
        target='q_time(.1,100 future slots) of q_vehicle(.1, latency-goodput); 32kbit,5ms,beta2ms; original Rref',
        history_cutoff='u-1',target_indices='u..u+99',updates=UPDATES.tolist())


def occupancy(seed, condition):
    family = condition['family']
    if family == 'switch':
        before = occupancy(seed,condition['before'])
        after = occupancy(seed,condition['after'])
        c = 200+condition['change']
        after[:c] = before[:c]
        uniforms = rng(seed,54023).random((T,M))
        for t in range(c,T):
            prev = ~after[t-1]
            busy = np.where(prev,uniforms[t]>=condition['after']['p10'],uniforms[t]<condition['after']['p01'])
            after[t] = ~busy
        return after
    busy = np.zeros((T,M),bool)
    if family == 'periodic':
        period,length,jitter = [condition[k] for k in ['period','busy','jitter']]
        for ch in range(M):
            phase = int(rng(seed,54020,ch).integers(period)); jit = rng(seed,54021,ch)
            for start in range(-phase,T,period):
                begin = max(0,start+int(jit.integers(-jitter,jitter+1)))
                busy[begin:min(T,begin+length),ch] = True
    elif family == 'markov':
        p01,p10 = condition['p01'],condition['p10']
        busy[0] = rng(seed,54022).random(M) < p01/(p01+p10)
        uniforms = rng(seed,54023).random((T,M))
        for t in range(1,T):
            busy[t] = np.where(busy[t-1],uniforms[t]>=p10,uniforms[t]<p01)
    elif family == 'semimarkov':
        for ch in range(M):
            gen = rng(seed,54024,ch); t=0; state=bool(gen.integers(2))
            while t<T:
                duration=int(gen.choice(condition['busy_durations' if state else 'idle_durations']))
                busy[t:min(t+duration,T),ch]=state
                t+=duration; state=not state
    else:
        raise ValueError(family)
    return ~busy


def save_trace(task, split, condition, seed):
    if split == 'confirmation':
        from .protocol import require_frozen
        require_frozen()
    path = output()/'data'/task/split/f"{condition['name']}_s{seed}.npz"
    if path.exists():
        meta = read(path.with_suffix('.json'))
        if meta['sha256'] != sha(path) or meta['condition'] != condition or meta['seed'] != seed:
            raise ValueError('cache identity mismatch')
        return path
    path.parent.mkdir(parents=True,exist_ok=True)
    if task == 'dqi':
        arrays,meta = physical(seed,condition)
    else:
        idle = occupancy(seed,condition)
        arrays,meta = dict(idle=idle,y=idle[UPDATES].astype(np.float32)),dict(seed=seed,condition=condition,
                         idle_hash=array_hash(idle),history_cutoff='u-1',target_indices='idle(u)')
    np.savez_compressed(path,**arrays)
    write(path.with_suffix('.json'),dict(meta,sha256=sha(path),split=split))
    return path


def load_trace(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def windows(array, history, updates=UPDATES):
    array = np.asarray(array)
    updates = np.asarray(updates)
    if np.any(updates<history) or np.any(updates>=len(array)):
        raise ValueError('invalid causal history bounds')
    if array.ndim==2: # occupancy: channel-independent scalar windows
        return np.stack([array[u-history:u].T for u in updates]).reshape(-1,history,1).astype(np.float32)
    return np.stack([array[u-history:u].reshape(history,-1) for u in updates]).astype(np.float32)


def train_specs(task, coverage):
    c = cfg(); result=[]
    for i,seed in enumerate(c['train_environment_seeds']):
        if task=='dqi':
            speed = 60 if coverage=='single' else c['dqi_train_speeds'][i%3]
            condition=dict(name=f'speed_{speed}',speed=speed,origin_stratum=(i//3)%3)
        else:
            condition = c['occupancy_train'][0 if coverage=='single' else i%9]
        result.append((condition,seed))
    return result


def val_specs(task):
    c=cfg()
    if task=='dqi':
        return [(dict(name=f'speed_{v}',speed=v,origin_stratum=(i//3)%3),s) for i,s in enumerate(c['validation_environment_seeds'])
                for v in [c['dqi_train_speeds'][i%3]]]
    # Exactly the covered training processes, new complete independent trajectories.
    return [(condition,c['validation_environment_seeds'][i]) for i,condition in enumerate(c['occupancy_train'])]
