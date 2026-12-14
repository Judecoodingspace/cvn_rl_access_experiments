"""Actual FIFO service and PU interference use one executed power."""
from collections import deque
import time
import numpy as np
from cvn_rl.simulation.revision_physics import rate_mbps
from .mac import winners


class AccessEnvironment:
    def __init__(self, bundle, panel):
        self.bundle = bundle; self.panel = panel
        self.queues = [deque() for _ in range(10)]
        self.current_channel = np.full(10, -1, int)
        self.load = np.zeros(10)
        self._begun = None

    def inventory(self):
        return {'packets': sum(map(len, self.queues)),
                'bits': sum(p[0] for q in self.queues for p in q)}

    def begin(self, t, active):
        if self._begun is not None:
            raise RuntimeError('slot already begun')
        self._begun = t
        self.generated = np.zeros(10, int); self.dropped = np.zeros(10, int)
        if active:
            for v, arrival in enumerate(self.bundle.arrays['arrivals'][t]):
                if arrival:
                    self.generated[v] = 1
                    if len(self.queues[v]) == 10:
                        self.dropped[v] = 1
                    else:
                        self.queues[v].append([32000., t])

    def queue_fields(self, v, t):
        q = self.queues[v]
        return len(q)/10, min((t-q[0][1])/1000, 1.) if q else 0.

    def execute(self, t, proposals):
        control_start=time.perf_counter()
        if self._begun != t or len(proposals) != 10:
            raise RuntimeError('begin the slot before execution')
        a = self.bundle.arrays
        attempted = np.array([p.channel >= 0 and bool(self.queues[i]) for i,p in enumerate(proposals)])
        for i,p in enumerate(proposals):
            if not np.isfinite(p.power_mw) or not 0 <= p.power_mw <= 1 or not -1 <= p.channel < 10:
                raise ValueError('invalid proposal')
            if p.channel < 0 and p.power_mw != 0:
                raise ValueError('no-access must have zero power')
            if p.channel >= 0 and not attempted[i]:
                raise ValueError('empty-queue request')
        won = winners(proposals, a['contention_priority'][t], self.panel)
        self.last_control_seconds=time.perf_counter()-control_start
        executed = np.zeros(10); served = np.zeros(10); completed = np.zeros(10, int)
        interference = np.zeros(10); requests = np.zeros(10, int)
        clip = np.zeros(10, bool); proposed = np.zeros(10)
        for v,p in enumerate(proposals):
            wrapper_start=time.perf_counter()
            if not attempted[v]:
                continue
            m = p.channel; requests[m] += 1; self.current_channel[v] = m; proposed[v] = p.power_mw
            if self.panel == 'A' and p.power_mw != 1.:
                raise ValueError('OL proposal must equal Pmax')
            if not won[v]:
                self.last_control_seconds+=time.perf_counter()-wrapper_start
                continue
            cap = a['cap_mw'][t,v,m]
            executed[v] = 1. if self.panel == 'A' else min(p.power_mw, cap)
            clip[v] = self.panel == 'B' and p.power_mw > cap
            self.last_control_seconds+=time.perf_counter()-wrapper_start
            interference[m] += executed[v]*a['gain_pu_true'][t,v,m]
            busy = bool(a['occupancy'][t,m])
            bits = 0.
            if executed[v] > 0 and not (self.panel == 'A' and busy):
                pu_i = a['pu_to_vt_interference_mw'][t,v,m] if self.panel == 'B' and busy else 0.
                bits = 1000*float(rate_mbps(a['gain_bs_true'][t,v,m], executed[v],
                            a['bandwidth_mhz'][t,m], a['noise_mw'][t,m], pu_i))
            while bits > 0 and self.queues[v]:
                packet = self.queues[v][0]; amount = min(bits, packet[0])
                packet[0] -= amount; bits -= amount; served[v] += amount
                if packet[0] <= 1e-9:
                    self.queues[v].popleft(); completed[v] += 1
        busy = a['occupancy'][t].astype(bool)
        violation = busy & (interference > a['pu_tolerance_mw'][t])
        tx = executed > 0
        access = np.array([tx[v] and (busy[p.channel] if self.panel == 'A' else violation[p.channel])
                           if p.channel >= 0 else False for v,p in enumerate(proposals)])
        lost = attempted & ~won if self.panel == 'A' else np.zeros(10, bool)
        queue = np.array([len(q) for q in self.queues])
        reward = np.clip(served/32000-self.dropped-.25*lost-2*access-.05*queue/10, -3, 2)
        self.load = requests/10
        self._begun = None
        return {'t': t, 'served_bits': served, 'generated': self.generated.copy(), 'dropped': self.dropped.copy(),
                'completed': completed, 'attempted': attempted, 'transmitted': tx, 'contention_lost': lost,
                'proposal_mw': proposed, 'executed_mw': executed, 'clip': clip,
                'interference_mw': interference, 'busy': busy.copy(), 'pu_violation': violation,
                'access_violation': access, 'reward': reward, 'queue_packets': queue,
                'inventory': self.inventory(), 'positive_proposals': proposed > 0,
                'panel':self.panel,'channels':np.array([p.channel for p in proposals])}
