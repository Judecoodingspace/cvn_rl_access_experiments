"""Causal BS/report/predictor/control-delivery chain, without MAC or RL."""
from __future__ import annotations

from collections import deque
import numpy as np

from cvn_rl.simulation.revision_physics import pathloss, dbm_to_mw
from .clock import Clock, microseconds
from .history import ReportCache, CausalHistory, Aggregation, TelemetrySample, position_samples, telemetry_samples
from .link import ControlLink
from .messages import BS_ID, encode, decode
from .workers import Worker
from . import workloads


class GuidanceEngine:
    def __init__(self, entry, initial_positions, velocities, pu_positions, dqi, occupancy,
                 budgets, *, stack_delay_us=0, ideal=False, budget_kind="diagnostic_not_measured"):
        self.budget_kind = budget_kind
        self.entry, self.ideal = entry, ideal
        self.positions = np.asarray(initial_positions, dtype=float).copy()
        self.velocities = np.asarray(velocities, dtype=float).copy()
        self.pu = np.asarray(pu_positions, dtype=float).copy()
        self.geometry_source_us = 0
        self.n, self.m = len(self.positions), len(self.pu)
        if self.positions.shape != (self.n, 3) or self.velocities.shape != self.positions.shape or self.pu.shape != (self.m, 3):
            raise ValueError("registered 3D geometry required")
        if set(budgets) != {"aggregation", "cap", "dqi", "occupancy", "rx"}:
            raise ValueError("all full-work-package budgets required")
        for value in budgets.values():
            for duration in (value.values() if isinstance(value, dict) else [value]):
                microseconds(duration)
        if isinstance(budgets["rx"], dict) and set(budgets["rx"]) != {"cap", "dqi", "theta"}:
            raise ValueError("all RX kinds required")
        self.budgets = dict(budgets)
        self.dqi, self.occupancy = dqi, occupancy
        self.clock = Clock()
        self.server = Worker(self.clock, "server", coalesce=True,
                             start_barrier=lambda kind: 4 if kind in {"dqi", "occupancy"} else 0)
        self.vt = [Worker(self.clock, f"vt{v}") for v in range(self.n)]
        self.link = ControlLink(self.clock, entry["control_link"], self.positions_at, entry["physics"]["bs_position_m"],
                                stack_delay_us=stack_delay_us, ideal=ideal)
        bandwidth = np.resize(np.asarray(entry["physics"]["bandwidth_mhz"]), self.m)
        fdmax = entry["physics"]["reference_max_speed_kmh"] / 3.6 * entry["physics"]["carrier_hz"] / 3e8
        self.reports, self.history = ReportCache(self.n, bandwidth, fdmax), CausalHistory(bandwidth)
        self.cam = {v: {"sequence": 0, "timestamp_us": 0, "position": self.positions[v].astype(np.float32)} for v in range(self.n)}
        self.incoming = {"cam": [], "telemetry": []}
        self.idle = deque(maxlen=50)
        self.vt_cache = [{} for _ in range(self.n)]
        self.receipts, self.snapshots = [], []
        self.sequences = {kind: 0 for kind in ("dqi", "theta", "cap")}
        self.last_source_slot = -1
        self.stale_rx = 0
        self.clock.at(0, "initial_cap_release", lambda: self.release("cap"), phase=4)

    def positions_at(self, now_us):
        return self.positions + self.velocities * ((now_us - self.geometry_source_us) / 1e6)

    def duration(self, component, kind=None):
        value = self.budgets[component]
        if isinstance(value, dict): value = value[kind]
        return 0 if self.ideal else value

    def send(self, kind, timestamp_us, fields, recipients):
        self.sequences[kind] += 1
        wire = encode(kind, self.sequences[kind], timestamp_us, BS_ID, self.m, **fields)
        return self.link.enqueue(wire, recipients, self.arrive)

    def arrive(self, wire, recipients, row):
        if row["direction"] == "UL":
            self.incoming[wire.kind].append(wire)
            if wire.kind == "telemetry":
                self.release("aggregation")
            return
        for v in recipients:
            def start(wire=wire, v=v):
                duration = self.duration("rx", wire.kind)
                return duration, workloads.receive(wire, self.m, self.vt_cache[v].get(wire.kind), self.clock.now_us+duration)
            def complete(result, status, v=v, row=row):
                if result is None:
                    self.stale_rx += 1
                    return
                kind = result["kind"]
                available = self.clock.now_us
                self.vt_cache[v][kind] = result
                receipt = {"vt": v, "kind": kind, "sequence": result["sequence"],
                    "message_id": row["message_id"], "source_us": result["timestamp_us"],
                    "arrival_us": row["arrival_us"], "available_us": available,
                    "source_age_us": available - result["timestamp_us"],
                    "theta_target_expired": kind == "theta" and available >= result["timestamp_us"] + 1000}
                self.receipts.append(receipt)
                self.clock.note("guidance_available", message_kind=kind,
                                **{k:v for k,v in receipt.items() if k != "kind"})
            self.vt[v].submit(f"rx_{wire.kind}", start, complete, metadata={"message_id": row["message_id"]})

    def release(self, component):
        def start():
            now = self.clock.now_us
            duration = self.duration(component)
            if component == "aggregation":
                buffers, self.incoming["telemetry"] = self.incoming["telemetry"], []
                result = workloads.aggregation(self.reports, buffers, now+duration)
                self.snapshots.append(dict(component=component, start_us=now, input_messages=len(buffers)))
            elif component == "cap":
                buffers, self.incoming["cam"] = self.incoming["cam"], []
                result = workloads.cap(self.entry, self.cam, buffers, self.pu, self.sequences['cap'], now+duration)
                self.sequences['cap'] += self.n
                self.snapshots.append(dict(component=component,start_us=now,input_messages=len(buffers),
                    cam_source_us=[result[0][v]['timestamp_us'] for v in range(self.n)]))
            elif component == "dqi":
                if len(self.history.records) < 200: return 0, None
                result = workloads.dqi(self.history, self.dqi, now, self.sequences['dqi'])
                self.sequences['dqi'] += 1
                self.snapshots.append(dict(component=component,start_us=now,origin_us=now//1000*1000,
                    source_upper_us=result[1]*1000 if result[1]>=0 else -1,
                    source_lower_us=result[2]*1000 if result[2]>=0 else -1))
            else:
                if len(self.idle) < 50: return 0, None
                result = workloads.occupancy(self.idle,self.occupancy,now,self.sequences['theta'])
                self.sequences['theta'] += 1
                self.snapshots.append(dict(component=component,start_us=now,origin_us=now//1000*1000,
                    source_upper_us=(now//1000-1)*1000))
            return duration, result
        def complete(result, status):
            if result is None:
                self.clock.note("component_not_ready", component=component)
                return
            now = self.clock.now_us
            if component == "aggregation":
                self.reports, agg = result
                self.history.schedule_aggregation(agg, now)
            elif component == "cap":
                self.cam, wires = result
                for v, wire in enumerate(wires): self.link.enqueue(wire,(v,),self.arrive)
            else:
                wire = result[0] if component == "dqi" else result
                self.link.enqueue(wire,tuple(range(self.n)),self.arrive)
        self.server.submit(component, start, complete)

    def feed_completed(self, row, source_slot, *, boundary_callback=None, emit_periodic=True):
        if source_slot != self.last_source_slot + 1:
            raise ValueError("consecutive completed physical slots required")
        boundary = (source_slot + 1) * 1000
        self.clock.run(boundary, inclusive=False)
        # Freeze driver values; callbacks do not read later rows through a mutable view.
        frozen = {key: np.array(row[key], copy=True) for key in
                  ("position_m", "velocity_m_s", "occupancy", "snr_db", "rss_dbm", "doppler_hz", "report_mask")}
        def world():
            self.positions, self.velocities = frozen["position_m"], frozen["velocity_m_s"]
            self.geometry_source_us = source_slot * 1000
            self.idle.append((~frozen["occupancy"]).astype(np.float32))
        def reports():
            if boundary % self.entry["reports"]["cam_period_us"] == 0:
                for sample in position_samples(frozen["position_m"], source_slot, boundary):
                    wire = encode("cam", sample.sequence, source_slot * 1000, sample.vehicle_id, self.m, position=sample.position_m)
                    self.link.enqueue(wire, ("bs",), self.arrive)
            if boundary % self.entry["reports"]["telemetry_period_us"] == 0:
                for sample in telemetry_samples(frozen, source_slot, boundary):
                    wire = encode("telemetry", sample.sequence, source_slot * 1000, sample.vehicle_id, self.m,
                                  snr=sample.snr_db, rss=sample.rss_dbm, doppler=sample.doppler_hz, valid=sample.valid)
                    self.link.enqueue(wire, ("bs",), self.arrive)
        def ticks():
            if boundary % 10000 == 0:
                self.release("cap")
                if boundary >= 200000:
                    self.release("dqi")
                if boundary >= 50000:
                    self.release("occupancy")
        self.clock.at(boundary, "world_completed", world, phase=1)
        if boundary_callback is not None:
            self.clock.at(boundary, "local_world_arrivals", boundary_callback, phase=1)
        if emit_periodic:
            self.clock.at(boundary, "periodic_reports", reports, phase=2)
        self.clock.at(boundary, "history_boundary", lambda: self.history.append(boundary), phase=3)
        if emit_periodic:
            self.clock.at(boundary, "guidance_ticks", ticks, phase=4)
        self.clock.run(boundary)
        self.last_source_slot = source_slot

    def summary(self):
        return {"num_vehicles": self.n, "num_channels": self.m, "clock_us": self.clock.now_us,
            "control_link": self.link.summary(), "server_jobs": len(self.server.jobs),
            "server_coalesced": self.server.coalesced, "guidance_receipts": len(self.receipts),
            "theta_expired_receipts": sum(r["theta_target_expired"] for r in self.receipts),
            "decoded_report_revision": self.reports.revision,
            "pending_encoded_uplink_messages": sum(len(v) for v in self.incoming.values()),
            "stale_vt_receipts": self.stale_rx, "budget_kind": self.budget_kind}
