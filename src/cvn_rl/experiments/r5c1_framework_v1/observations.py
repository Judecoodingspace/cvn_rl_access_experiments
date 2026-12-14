import numpy as np
from .mac import mask
from .schemas import DecisionContext, frozen


def context(row, env, view, guide, vehicle, free, position, active_index, global_controlled):
    panel = 'A' if row.startswith('A') else 'B'
    queue, hol = env.queue_fields(vehicle, view.t)
    local, nominal = mask(panel, view.sensing_idle[vehicle], view.cap_mw[vehicle], free, queue > 0)
    identity = (vehicle+.5)/10
    if row == 'B1':
        prior = view.amplitude_history[-1,vehicle]/guide.mcp_scale if len(view.amplitude_history) else np.zeros(10)
        obs = np.concatenate([prior, guide.mcp_prediction[vehicle]/guide.mcp_scale, view.cap_mw[vehicle],
                              env.load, free, [queue, hol, identity, position/9]])
    elif row in ['A2','B2']:
        channel = np.zeros(10)
        if env.current_channel[vehicle] >= 0:
            channel[env.current_channel[vehicle]] = 1
        fresh, age = guide.fresh(view.t)
        obs = np.concatenate([fresh, guide.theta, view.prior_cqi[vehicle], channel, [0,0,queue,hol],
                              env.load, [identity, float(guide.dqi_source>=0), float(guide.theta_source>=0)],
                              view.cap_mw[vehicle], np.full(10, age/1000)])
        if row == 'B2':
            obs = np.concatenate([obs, free, [position/9]])
    else:
        obs = np.empty(0)
    expected = {'A1':0, 'A2':77, 'B1':54, 'B2':88}[row]
    if len(obs) != expected or not np.all(np.isfinite(obs)):
        raise ValueError('observation schema/finite check')
    return DecisionContext(vehicle, view.t, active_index, global_controlled, frozen(obs.astype(np.float32)),
                           frozen(nominal), frozen(local), frozen(view.sensing_idle[vehicle] <= .5), queue > 0,
                           frozen(view.cap_mw[vehicle]))
