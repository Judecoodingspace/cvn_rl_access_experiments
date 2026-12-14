"""Local-window VT-BS propagation and independent exogenous processes."""
from __future__ import annotations

from types import SimpleNamespace
import numpy as np
from scipy.special import j0
from cvn_rl.simulation.revision_physics import umi_los, radial_speed, rate_mbps, dbm_to_mw
from cvn_rl.experiments.r5c2_v2.data import raw_features
from .protocol import ROOT, read, array_hash

T, N, M = 5300, 15, 10


def rng(seed, domain, *index):
    return np.random.default_rng(np.random.SeedSequence([int(seed),domain,*index]))


def check_seed(ctx, seed):
    key = 'preflight_seeds' if ctx['preflight'] else 'test_seeds'
    if seed not in ctx['contract']['data'][key]:
        raise ValueError('seed is outside this namespace')


def geometry(seed, case):
    tau = int(rng(seed,54004).integers(0,4481))*10
    x0 = rng(seed,54010).uniform(-150,150,N)
    direction = np.where(np.arange(N)%2 == 0,1.,-1.)
    speed = np.full(T,60.)
    if case in ['M1','M2']:
        speed[:] = 30 if case == 'M1' else 120
    if case == 'M3':
        speed[2200:3700] = 30
        speed[3700:] = 120
    if case == 'J1':
        speed[2700:] = 120
    displacement = np.r_[0,np.cumsum(speed[:-1]/3.6*.001)]
    position = np.zeros((T,N,3))
    position[:,:,0] = x0[None,:] + direction[None,:]*(60/3.6*tau*.001 + displacement[:,None])
    position[:,:,1],position[:,:,2] = 20,1.5
    velocity = np.zeros_like(position)
    velocity[:,:,0] = speed[:,None]/3.6*direction
    return position,velocity,speed,dict(tau_slots=tau,x0=x0.tolist(),directions=direction.tolist())


def physical(ctx, seed, case, debug=False):
    check_seed(ctx,seed)
    spec = read(ROOT/ctx['contract']['reference']['inherit_physics_and_generation_settings_from'])['physics']
    position,velocity,speed,info = geometry(seed,case)
    delta = position[:,:,None,:]-np.asarray(spec['bs_position_m'])[None,None,None,:]
    d2,d3 = np.linalg.norm(delta[...,:2],axis=-1),np.linalg.norm(delta,axis=-1)
    # Channel-independent geometry is broadcast over the ten frequencies/resources.
    pl = np.broadcast_to(umi_los(d2,d3,spec['carrier_hz']),(T,N,M))
    radial = radial_speed(position,velocity,np.asarray(spec['bs_position_m']))
    alpha = j0(2*np.pi*np.abs(radial)*spec['carrier_hz']/3e8*.001)
    sigma = 6. if case == 'C1' else 4.
    innovations = rng(seed,54011).normal(size=(T,N,M))
    scatter_rng = rng(seed,54012)
    innovations_z = (scatter_rng.normal(size=(T,N,M))+1j*scatter_rng.normal(size=(T,N,M)))/np.sqrt(2)
    shadow = np.empty_like(innovations)
    scatter = np.empty_like(innovations_z)
    shadow[0] = sigma*innovations[0]
    scatter[0] = innovations_z[0]
    for t in range(1,T):
        ash = np.exp(-np.linalg.norm(velocity[t-1],axis=-1)*.001/10)[:,None]
        shadow[t] = ash*shadow[t-1]+np.sqrt(1-ash**2)*sigma*innovations[t]
        a = alpha[t,:,None]
        scatter[t] = a*scatter[t-1]+np.sqrt(np.maximum(1-a*a,0))*innovations_z[t]
    k = 10**(.3)
    fading = np.abs(np.sqrt(k/(k+1))+np.sqrt(1/(k+1))*scatter)**2
    if case == 'C2':
        fading = np.abs(scatter)**2
    elif case == 'J1':
        fading[2700:] = np.abs(scatter[2700:])**2
    gain = np.power(10.,-(pl+shadow)/10)*fading
    bandwidth = np.broadcast_to(np.resize(np.asarray(spec['bandwidth_mhz']),M),(T,M)).copy()
    noise = dbm_to_mw(spec['thermal_noise_dbm_hz']+spec['receiver_noise_figure_db'])*bandwidth*1e6
    rx = spec['p_ref_mw']*gain
    snr = 10*np.log10(rx/noise[:,None,:])
    rss = 10*np.log10(rx)
    rates = rate_mbps(gain,spec['p_ref_mw'],bandwidth[:,None,:],noise[:,None,:])
    doppler = np.abs(radial)*spec['carrier_hz']/3e8
    rho = np.clip(1-doppler.max(axis=1)/(120/3.6*spec['carrier_hz']/3e8),0,1)
    rho = np.broadcast_to(rho[:,None],(T,M)).copy()
    b = SimpleNamespace(arrays=dict(report_mask=np.ones((T,N,M),bool),snr_db=snr,rss_dbm=rss,
                                   bandwidth_mhz=bandwidth,rho=rho))
    features = raw_features(b)
    key = np.asarray([0,199,2199,2200,2699,2700,3699,3700,5199,5299])
    arrays = dict(rate_mbps=rates,features=features,speed_kmh=speed.astype(np.float32),
                  position_keyframes=position[key],keyframe_slots=key)
    info.update(case=case,rate_hash=array_hash(rates),feature_hash=array_hash(features),
        position_hash=array_hash(position),velocity_hash=array_hash(velocity),
        prefix_2700_hash=array_hash(position[:2700],velocity[:2700],rates[:2700],features[:2700]),
        min_distance_m=float(d2.min()),max_distance_m=float(d2.max()),
        input_min=features.min(axis=(0,1)).tolist(),input_max=features.max(axis=(0,1)).tolist())
    if debug:
        return arrays,info,dict(position=position,velocity=velocity,scatter=scatter,shadow=shadow)
    return arrays,info


def occupancy(ctx, seed, case):
    check_seed(ctx,seed)
    busy = np.zeros((T,M),bool)
    period,length,jitter = (80,32,8) if case == 'P1' else (50,35,5) if case == 'P2' else (50,20,5)
    phases = []
    for channel in range(M):
        phase = int(rng(seed,54020,channel).integers(period))
        phases.append(phase)
        jit = rng(seed,54021,channel)
        for start in range(-phase,T,period):
            begin = max(0,start+int(jit.integers(-jitter,jitter+1)))
            busy[begin:min(T,begin+length),channel] = True
    uniforms = rng(seed,54023).random((T,M))
    if case == 'P3':
        busy[0] = rng(seed,54022).random(M) < .4
        first = 1
    elif case == 'J1':
        first = 2700
    else:
        first = T
    for t in range(first,T):
        busy[t] = np.where(busy[t-1],uniforms[t] >= .12,uniforms[t] < .08)
    idle = ~busy
    changes = np.flatnonzero(np.diff(busy[:,0].astype(int)) != 0)+1
    runs = np.diff(np.r_[0,changes,T])
    return dict(idle=idle),dict(case=case,phases=phases,idle_hash=array_hash(idle),
        prefix_2700_hash=array_hash(idle[:2700]),busy_fraction=float(busy.mean()),
        channel0_run_mean=float(runs.mean()),channel0_run_count=int(len(runs)))


def exogenous(ctx, seed, case, idle):
    check_seed(ctx,seed)
    pd,pfa,arrival = np.full(T,.9),np.full(T,.1),np.full(T,.5)
    if case == 'S1': pd[:] = .7
    if case == 'S2': pfa[:] = .3
    if case == 'L1': arrival[:] = .2
    if case == 'L2': arrival[:] = .8
    if case == 'J1':
        pd[2700:],pfa[2700:],arrival[2700:] = .7,.3,.8
    u = rng(seed,54030).random((T,N,M))
    sense = np.where(idle[:,None,:],u >= pfa[:,None,None],u >= pd[:,None,None])
    packets = rng(seed,54040).random((T,N)) < arrival[:,None]
    return dict(sensing_bits=np.packbits(sense,bitorder='little'),
                arrival_bits=np.packbits(packets,bitorder='little')),dict(
        sensing_shape=[T,N,M],arrival_shape=[T,N],bitorder='little',
        sensing_hash=array_hash(sense),arrival_hash=array_hash(packets),
        sensing_idle_fraction=float(sense.mean()),arrival_fraction=float(packets.mean()))
