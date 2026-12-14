"""Online work packages shared by the event executor and W6 measurements.

Preparation is isolated from publication. Encoded outputs and staged caches
become visible only when the simulated worker completes the measured budget.
Event/ledger administration and radio serialization are separate costs.
"""
import copy
import itertools
import numpy as np
from cvn_rl.simulation.revision_physics import pathloss, dbm_to_mw
from .history import TelemetrySample
from .messages import BS_ID, encode, decode


def aggregation(cache, buffers, available_us):
    staged = copy.copy(cache)
    for key in ('bandwidth','values','valid','source','available','last_sequence'):
        setattr(staged,key,getattr(cache,key).copy())
    staged.pending = list(cache.pending)
    staged.counter = itertools.count(max((row[1] for row in staged.pending),default=-1)+1)
    for wire in buffers:
        row = decode(wire.data, cache.m)
        if row['timestamp_us'] % 1000:
            raise ValueError('telemetry source must lie on slot grid')
        sample = TelemetrySample(row['sender_id'], row['sequence'], row['timestamp_us']//1000,
            row['timestamp_us']+1000, row['snr'], row['rss'], row['doppler'], row['valid'])
        staged.enqueue(sample, available_us)
    staged.advance(available_us)
    return staged, staged.aggregate(available_us)


def cap(entry, cam, buffers, pu, sequence, available_us):
    n, m = len(cam), len(pu)
    staged = {v: dict(row) for v, row in cam.items()}
    for wire in buffers:
        row = decode(wire.data, m)
        if row['sequence'] > staged[row['sender_id']]['sequence']:
            staged[row['sender_id']] = row
    positions = np.stack([staged[v]['position'] for v in range(n)])
    delta = positions[:, None, :] - pu[None]
    d2, d3 = np.linalg.norm(delta[..., :2], axis=-1), np.linalg.norm(delta, axis=-1)
    p = entry['physics']
    gain = 10 ** (-pathloss(d2, d3, p)/10)
    values = np.minimum(p['p_max_mw'], dbm_to_mw(p['pu_tolerance_dbm']) /
                        (p['protection_margin']*gain)).astype(np.float32)
    wires = [encode('cap', sequence+v+1, available_us, BS_ID, m, cap=values[v]) for v in range(n)]
    return staged, wires


def dqi(history, predictor, now_us, sequence):
    window = history.window(now_us)
    latest = history.records[-1].aggregation
    source = int(latest.source_upper.max())
    origin = now_us//1000
    raw = predictor.predict(window, forecast_origin_slot=origin, source_upper_slot=source)
    wire = encode('dqi', sequence+1, origin*1000, BS_ID, window.shape[1],
                  raw=raw, rho=window[-1, :, 3].copy())
    return wire, source, int(latest.source_lower.min())


def occupancy(idle, predictor, now_us, sequence):
    window = np.stack(idle)
    origin = now_us//1000
    theta = predictor.predict(window, forecast_origin_slot=origin, source_upper_slot=origin-1)
    return encode('theta', sequence+1, origin*1000, BS_ID, len(theta), theta=theta)


def receive(wire, m, previous, available_us):
    result = decode(wire.data, m)
    if previous and result['sequence'] <= previous['sequence']:
        return None
    for value in result.values():
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
    return dict(result, available_us=available_us)


def representation(obs, previous, win, wres, leak):
    candidate = np.tanh(win@obs+wres@previous)
    encoded = ((1-leak)*previous+leak*candidate).astype(np.float32)
    return np.concatenate((obs, encoded)).astype(np.float32), encoded


def masked_action(head, representation, mask, exploration, epsilon):
    import torch
    with torch.inference_mode():
        q = head(torch.from_numpy(representation[None])).numpy()[0].copy()
    q[~mask] = -np.inf
    action = int(np.argmax(q))
    if epsilon > 0 and exploration.random() < epsilon:
        action = int(exploration.choice(np.flatnonzero(mask)))
    return action
