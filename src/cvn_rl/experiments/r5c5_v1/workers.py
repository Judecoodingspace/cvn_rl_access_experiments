"""Nonpreemptive FIFO workers; optional one-pending-token/component coalescing."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from .clock import microseconds


@dataclass
class Job:
    kind: str
    start_function: object
    complete_function: object
    release_us: int
    first_release_us: int
    metadata: dict = field(default_factory=dict)
    deadline_us: int | None = None


class Worker:
    def __init__(self, clock, name, *, coalesce=False, start_barrier=None):
        self.clock, self.name, self.coalesce = clock, name, coalesce
        self.active = None
        self.pending = deque()
        self.coalesced = 0
        self.jobs = []
        self.start_barrier = start_barrier

    def submit(self, kind, start, complete, *, metadata=None, deadline_us=None):
        now = self.clock.now_us
        if deadline_us is not None:
            microseconds(deadline_us)
        if self.coalesce:
            for job in self.pending:
                if job.kind == kind:
                    job.release_us, job.start_function, job.complete_function = now, start, complete
                    job.metadata = dict(metadata or {})
                    self.coalesced += 1
                    self.clock.note("worker_coalesced", worker=self.name, component=kind, first_release_us=job.first_release_us)
                    return job
        job = Job(kind, start, complete, now, now, dict(metadata or {}), deadline_us)
        self.pending.append(job)
        self._next()
        return job

    def _next(self):
        if self.active is not None or not self.pending:
            return
        job = self.pending.popleft()
        self.active = job
        barrier = self.start_barrier(job.kind) if self.start_barrier else 0
        if self.clock.now_us % 1000 == 0 and self.clock.phase < barrier:
            self.clock.at(self.clock.now_us, "worker_start_boundary", lambda: self._start(job), phase=barrier)
        else:
            self._start(job)

    def _start(self, job):
        start_us = self.clock.now_us
        duration_us, result = job.start_function()
        microseconds(duration_us)
        finish_us = start_us + duration_us
        row = self.clock.note("worker_start", worker=self.name, component=job.kind, release_us=job.release_us,
            first_release_us=job.first_release_us, start_us=start_us, finish_us=finish_us,
            queue_wait_us=start_us - job.release_us, duration_us=duration_us, metadata=job.metadata)
        self.jobs.append(row)
        def finish():
            status = "deadline_miss" if job.deadline_us is not None and finish_us >= job.deadline_us else "completed"
            row["completion_status"] = status
            self.clock.note("worker_finish", worker=self.name, component=job.kind, start_us=start_us,
                            finish_us=finish_us, completion_status=status)
            self.active = None
            job.complete_function(None if status == "deadline_miss" else result, status)
            self._next()
        self.clock.at(finish_us, "worker_completion", finish, metadata={"worker": self.name, "component": job.kind})

