"""B1 observation/mask from local sensing, queue and actually decoded caches."""
import numpy as np
from .schema import CHANNEL_FIELDS, SCALAR_FIELDS, state_spec


def build_state(entry, *, now_us, vt, vehicles, sensing, previous_rate, r_ref,
                cache, hol, queue_length, last_channel, previous_proxy,
                last_result, cycle, backoff):
    m=len(sensing)
    if not np.isfinite(r_ref) or r_ref<=0:
        raise ValueError("train-only positive Rref required")
    for row in cache.values():
        if row["available_us"]>now_us or row["timestamp_us"]>now_us:
            raise ValueError("cache is not yet available")
    dq,theta,cap=(cache.get(k) for k in ("dqi","theta","cap"))
    age=lambda row: (now_us-row["timestamp_us"])/1000 if row else 0.
    fresh=np.full(m,.5)
    if dq:
        f=entry["freshness"]
        validity=f["minimum_ms"]+(f["maximum_ms"]-f["minimum_ms"])*np.clip(dq["rho"],0,1)
        discount=np.where(age(dq)>validity,0.,np.exp(-age(dq)/validity))
        fresh=np.clip(dq["raw"]*discount,0,1)
    cap_values=np.clip(cap["cap"]/entry["physics"]["p_max_mw"],0,1) if cap else np.zeros(m)
    onehot=np.zeros(m)
    if last_channel>=0:
        onehot[last_channel]=1
    fields=dict(delta=np.asarray(sensing),fresh_dqi=fresh,
        theta=np.clip(theta["theta"],0,1) if theta else np.full(m,.5),
        current_cqi=np.clip(np.asarray(previous_rate)/r_ref,0,1),current_channel=onehot,
        previous_channel_load=np.asarray(previous_proxy),power_cap=cap_values,
        dqi_age=np.full(m,np.clip(age(dq)/1000,0,1)),
        dwell_remaining=0.,blackout_remaining=0.,queue_occupancy=queue_length/entry["packets"]["queue_capacity"],
        hol_age=np.clip((now_us-hol["arrival_us"])/1e6,0,1) if hol else 0.,
        vehicle_context=(vt+.5)/vehicles,dqi_available=float(dq is not None),
        prediction_available=float(theta is not None),cap_available=float(cap is not None),
        cap_age=np.clip(age(cap)/1000,0,1),theta_age=np.clip(age(theta)/1000,0,1),
        backoff_remaining=backoff/31.,mac_failures=min(cycle["failures"]/4,1.) if cycle else 0.,
        last_mac_result=float(last_result),request_active=float(cycle is not None),
        request_elapsed=np.clip((now_us-cycle["first_release_us"])/10000,0,1) if cycle else 0.)
    state=np.concatenate([np.atleast_1d(fields[k]) for k in CHANNEL_FIELDS+SCALAR_FIELDS]).astype(np.float32)
    if state.shape!=(state_spec(m)["input_dim"],) or not np.all(np.isfinite(state)):
        raise ValueError("invalid observation")
    mask=np.zeros(1+2*m,bool);mask[0]=True
    if hol is not None and backoff==0:
        mask[1::2]=np.asarray(sensing)>entry["mask"]["sensing_idle_min"]
        mask[2::2]=cap_values>entry["mask"]["normalized_cap_min"]
    state.setflags(write=False);mask.setflags(write=False)
    return state,mask
