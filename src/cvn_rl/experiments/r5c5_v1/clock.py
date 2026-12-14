"""Integer-microsecond event clock with stable ordering and causal closures."""
from __future__ import annotations

import heapq
import itertools


def microseconds(value):
    if type(value) is not int or value < 0:
        raise ValueError("nonnegative integer microseconds required")
    return value


class Clock:
    def __init__(self, *, max_events_per_timestamp=100000):
        self.now_us, self.phase, self.current_event_id = 0, 0, None
        self.queue, self.ledger = [], []
        self.counter = itertools.count(1)
        self.limit = max_events_per_timestamp

    def at(self, time_us, kind, callback, *, phase=0, metadata=None):
        microseconds(time_us)
        if time_us < self.now_us or type(phase) is not int or phase < 0:
            raise ValueError("event cannot be backdated or have negative phase")
        if time_us == self.now_us:
            phase = max(phase, self.phase)
        identifier = next(self.counter)
        record = {"event_id": identifier, "parent_id": self.current_event_id, "kind": kind,
                  "time_us": time_us, "phase": phase, "metadata": dict(metadata or {}), "status": "scheduled"}
        heapq.heappush(self.queue, (time_us, phase, identifier, callback, record))
        self.ledger.append(record)
        return identifier

    def note(self, kind, **fields):
        record = {"event_id": next(self.counter), "parent_id": self.current_event_id,
                  "time_us": self.now_us, "phase": self.phase, "kind": kind, "status": "observed", **fields}
        self.ledger.append(record)
        return record

    def run(self, until_us, *, inclusive=True):
        microseconds(until_us)
        if until_us < self.now_us:
            raise ValueError("clock cannot move backwards")
        last_time, events = None, 0
        while self.queue and (self.queue[0][0] <= until_us if inclusive else self.queue[0][0] < until_us):
            time, phase, identifier, callback, record = heapq.heappop(self.queue)
            events = events + 1 if last_time == time else 1
            last_time = time
            if events > self.limit:
                raise ValueError("zero-time event closure exceeded guard")
            self.now_us, self.phase, self.current_event_id = time, phase, identifier
            record["status"] = "running"
            try:
                callback()
                record["status"] = "completed"
            except Exception:
                record["status"] = "failed"
                raise
            finally:
                self.current_event_id = None
        if until_us > self.now_us:
            self.now_us, self.phase = until_us, 0

