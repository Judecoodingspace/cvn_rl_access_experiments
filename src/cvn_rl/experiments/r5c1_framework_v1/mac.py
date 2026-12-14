import numpy as np


def order(t, n=10):
    return np.roll(np.arange(n), -(t % n))


def mask(panel, sensing, cap, free, has_queue):
    local = np.zeros(11, bool); local[0] = True
    if has_queue:
        local[1:] = np.asarray(sensing) > .5 if panel == 'A' else (np.asarray(cap) > .2) & free
    nominal = np.zeros(21, bool); nominal[0] = True
    nominal[(1 if panel == 'A' else 2)::2] = local[1:]
    return local, nominal


def winners(proposals, priority, panel):
    won = np.zeros(len(proposals), bool)
    for channel in range(10):
        ids = [i for i,p in enumerate(proposals) if p.channel == channel and p.power_mw > 0]
        if panel == 'B' and len(ids) > 1:
            raise ValueError('UL channel reserved twice')
        if ids:
            won[min(ids, key=lambda i: (priority[i, channel], i))] = True
    return won
