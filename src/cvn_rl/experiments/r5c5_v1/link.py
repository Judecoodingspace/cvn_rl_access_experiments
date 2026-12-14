"""Shared UL/DL FIFO serialization, geometry propagation and per-message stack."""
from __future__ import annotations

from collections import deque
import math
import numpy as np


class ControlLink:
    def __init__(self, clock, settings, positions_at, bs_position, *, stack_delay_us=0, ideal=False):
        if type(stack_delay_us) is not int or stack_delay_us not in (0, 100, 500, 1000, 5000, 10000):
            raise ValueError("unknown stack delay point")
        self.clock, self.settings, self.positions_at = clock, settings, positions_at
        self.bs = np.asarray(bs_position, dtype=float)
        self.stack, self.ideal = stack_delay_us, ideal
        self.queue, self.records = deque(), []
        self.active = None
        self.queued_bits = self.peak_backlog_bits = 0

    def enqueue(self, wire, recipients, arrived):
        recipients = tuple(recipients)
        uplink = wire.kind in {"cam", "telemetry"}
        positions = np.asarray(self.positions_at(self.clock.now_us))
        n = len(positions)
        if (not recipients or (uplink and (recipients != ("bs",) or not 0 <= wire.sender_id < n))
                or (not uplink and (wire.sender_id != 65535 or any(type(v) is not int or not 0 <= v < n for v in recipients)))
                or len(recipients) != len(set(recipients))):
            raise ValueError("invalid control message route")
        row = {"message_id": len(self.records) + 1, "kind": wire.kind, "direction": "UL" if uplink else "DL",
               "sequence": wire.sequence, "timestamp_us": wire.timestamp_us, "sender_id": wire.sender_id,
               "bits": wire.bits, "enqueue_us": self.clock.now_us, "recipients": list(recipients), "status": "queued"}
        self.records.append(row)
        self.queue.append((wire, recipients, arrived, row))
        self.queued_bits += wire.bits
        self.peak_backlog_bits = max(self.peak_backlog_bits, self.queued_bits)
        self._next()
        return row

    def _next(self):
        if self.active is not None or not self.queue:
            return
        wire, recipients, callback, row = self.queue.popleft()
        self.queued_bits -= wire.bits
        self.active = row
        start = self.clock.now_us
        positions = np.asarray(self.positions_at(start), dtype=float)
        if positions.ndim != 2 or positions.shape[1] != 3 or not np.isfinite(positions).all():
            raise ValueError("finite true geometry at TX start required")
        indices = [wire.sender_id] if row["direction"] == "UL" else recipients
        distance = float(np.linalg.norm(positions[list(indices)] - self.bs, axis=1).max())
        tx = 0 if self.ideal else (wire.bits * 1000000 + self.settings["rate_bps"] - 1) // self.settings["rate_bps"]
        propagation = 0 if self.ideal else math.ceil(distance / self.settings["speed_of_light_mps"] * 1e6)
        stack = 0 if self.ideal else self.stack
        end, arrival = start + tx, start + tx + propagation + stack
        row.update(tx_start_us=start, tx_end_us=end, arrival_us=arrival, tx_wait_us=start - row["enqueue_us"],
                   tx_duration_us=tx, distance_m=distance, propagation_us=propagation, stack_delay_us=stack, status="transmitting")
        self.clock.note("tx_start", message_id=row["message_id"], direction=row["direction"], bits=wire.bits,
                        start_us=start, finish_us=end, arrival_us=arrival)
        def end_tx():
            row["status"] = "transmitted"
            self.active = None
            self.clock.note("tx_end", message_id=row["message_id"])
            self._next()
        def arrive():
            row["status"] = "received"
            self.clock.note("message_arrival", message_id=row["message_id"], kind_name=wire.kind, recipients=list(recipients))
            callback(wire, recipients, row)
        self.clock.at(end, "tx_complete", end_tx)
        self.clock.at(arrival, "control_arrival", arrive)

    def summary(self):
        return {"messages": len(self.records), "offered_bits": sum(r["bits"] for r in self.records),
                "transmitted_bits": sum(r["bits"] for r in self.records if r["status"] in {"transmitted", "received"}),
                "received_messages": sum(r["status"] == "received" for r in self.records),
                "undelivered_messages": sum(r["status"] != "received" for r in self.records),
                "queued_bits_at_end": self.queued_bits, "peak_queued_bits": self.peak_backlog_bits,
                "stack_delay_us": self.stack, "ideal": self.ideal}
