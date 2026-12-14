"""Causal report/cache/history primitives; no future truth input or network model."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import heapq
import itertools

import numpy as np

GRID_US = 1000
HISTORY_STEPS = 200
FEATURES = ("snr_q10_db", "rss_q10_dbm", "bandwidth_mhz", "doppler_coherence")
SEMANTICS = {
    "version": "r5c5_received_history_v1", "grid_us": GRID_US, "history_steps": HISTORY_STEPS,
    "telemetry_period_us": 10000, "sample": "previous_completed_slot",
    "initial_snr_rss_rho": 0., "bandwidth_known": True, "received_float_dtype": "float32",
    "hold": "completed_aggregation_only", "late_history_rewrite": False,
    "sequence_scope": "per_vehicle_message", "invalid_channel": "hold_previous_valid_sample",
    "window": "F[u-200:u], forecast_origin=u", "variance_floor_for_scaler": 1e-8,
}


def history_semantics(branch="stress"):
    if branch == "stress":
        return dict(SEMANTICS)
    if branch != "nominal":
        raise ValueError("unknown input branch")
    return dict(SEMANTICS, version="r5c5_nominal_measurement_history_v1", telemetry_period_us=1000,
                input_source="paper_causal_measurements", acquisition_transport="unspecified_not_free_telemetry")


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def _readonly(value, dtype):
    array = np.array(value, dtype=dtype, copy=True, order="C")
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class TelemetrySample:
    vehicle_id: int
    sequence: int
    source_slot: int
    emit_us: int
    snr_db: np.ndarray
    rss_dbm: np.ndarray
    doppler_hz: np.ndarray
    valid: np.ndarray

    def __post_init__(self):
        for name in ("vehicle_id", "sequence", "source_slot", "emit_us"):
            object.__setattr__(self, name, _integer(getattr(self, name), name))
        if self.emit_us < (self.source_slot + 1) * GRID_US:
            raise ValueError("telemetry must sample a completed slot")
        for name in ("snr_db", "rss_dbm", "doppler_hz"):
            object.__setattr__(self, name, _readonly(getattr(self, name), np.float32))
        object.__setattr__(self, "valid", _readonly(self.valid, bool))
        if self.snr_db.ndim != 1 or not self.snr_db.size or any(
                value.shape != self.snr_db.shape for value in (self.rss_dbm, self.doppler_hz, self.valid)):
            raise ValueError("one matching channel vector per telemetry field required")
        if any(not np.all(np.isfinite(value[self.valid])) for value in (self.snr_db, self.rss_dbm, self.doppler_hz)):
            raise ValueError("nonfinite valid telemetry")
        if np.any(self.doppler_hz[self.valid] < 0):
            raise ValueError("negative Doppler magnitude")


@dataclass(frozen=True)
class PositionSample:
    vehicle_id: int
    sequence: int
    source_slot: int
    emit_us: int
    position_m: np.ndarray
    registered_initial: bool = False

    def __post_init__(self):
        for name in ("vehicle_id", "sequence", "source_slot", "emit_us"):
            object.__setattr__(self, name, _integer(getattr(self, name), name))
        object.__setattr__(self, "position_m", _readonly(self.position_m, np.float32))
        if self.position_m.shape != (3,) or not np.all(np.isfinite(self.position_m)):
            raise ValueError("finite three-coordinate CAM required")
        if self.registered_initial:
            if self.source_slot != 0 or self.emit_us != 0:
                raise ValueError("initial registration is slot0 only")
        elif self.emit_us < (self.source_slot + 1) * GRID_US:
            raise ValueError("CAM must sample a completed slot")


def telemetry_samples(row: dict, source_slot: int, emit_us: int):
    if emit_us <= 0 or emit_us % 10000 or source_slot != emit_us // GRID_US - 1:
        raise ValueError("10ms telemetry uses the previous completed slot")
    return measurement_samples(row, source_slot, emit_us, period_us=10000)


def measurement_samples(row: dict, source_slot: int, emit_us: int, *, period_us=1000):
    if emit_us <= 0 or emit_us % GRID_US or source_slot != emit_us // GRID_US - 1:
        raise ValueError("causal measurements use the previous completed slot")
    fields = [np.asarray(row[name]) for name in ("snr_db", "rss_dbm", "doppler_hz", "report_mask")]
    if fields[0].ndim != 2 or any(f.shape != fields[0].shape for f in fields):
        raise ValueError("telemetry row requires [vehicles, channels]")
    if period_us not in {1000, 10000} or emit_us % period_us:
        raise ValueError("measurement period must match its branch")
    return [TelemetrySample(v, emit_us // period_us, source_slot, emit_us, *(f[v] for f in fields))
            for v in range(fields[0].shape[0])]


def position_samples(positions, source_slot: int, emit_us: int, registered_initial=False):
    if not registered_initial and (emit_us <= 0 or emit_us % 100000 or source_slot != emit_us // GRID_US - 1):
        raise ValueError("100ms CAM uses the previous completed slot")
    positions = np.asarray(positions)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("CAM requires [vehicles, 3]")
    return [PositionSample(v, emit_us // 100000, source_slot, emit_us, p, registered_initial)
            for v, p in enumerate(positions)]


@dataclass(frozen=True)
class Aggregation:
    features: np.ndarray
    source_lower: np.ndarray
    source_upper: np.ndarray
    report_available_us: np.ndarray
    snapshot_us: int
    revision: int

    def __post_init__(self):
        object.__setattr__(self, "features", _readonly(self.features, np.float32))
        for name in ("source_lower", "source_upper", "report_available_us"):
            object.__setattr__(self, name, _readonly(getattr(self, name), np.int64))
        if self.features.ndim != 2 or self.features.shape[1] != 4 or any(
                getattr(self, name).shape != (len(self.features),) for name in ("source_lower", "source_upper", "report_available_us")):
            raise ValueError("aggregation shape mismatch")
        _integer(self.snapshot_us, "snapshot_us")
        _integer(self.revision, "revision")
        if not np.all(np.isfinite(self.features)) or np.any(self.report_available_us > self.snapshot_us):
            raise ValueError("aggregation contains unavailable or nonfinite data")
        if np.any(self.source_upper >= self.snapshot_us // GRID_US):
            raise ValueError("aggregation reads an incomplete/future source slot")


class ReportCache:
    def __init__(self, vehicles, bandwidth_mhz, maximum_doppler_hz):
        self.n = _integer(vehicles, "vehicles")
        self.bandwidth = _readonly(bandwidth_mhz, np.float32)
        self.m = len(self.bandwidth)
        if not self.n or self.bandwidth.ndim != 1 or not self.m or not np.all(np.isfinite(self.bandwidth)) or np.any(self.bandwidth <= 0) or not np.isfinite(maximum_doppler_hz) or maximum_doppler_hz <= 0:
            raise ValueError("positive report cache dimensions/bandwidth/Doppler reference required")
        self.maximum_doppler_hz = float(maximum_doppler_hz)
        self.values = np.zeros((self.n, self.m, 3), np.float32)
        self.valid = np.zeros((self.n, self.m), bool)
        self.source = np.full((self.n, self.m), -1, np.int64)
        self.available = np.zeros((self.n, self.m), np.int64)
        self.last_sequence = np.full(self.n, -1, np.int64)
        self.pending = []
        self.counter = itertools.count()
        self.clock_us = self.revision = self.stale_messages = 0

    def enqueue(self, sample: TelemetrySample, available_us: int):
        available_us = _integer(available_us, "available_us")
        if sample.vehicle_id >= self.n or sample.snr_db.shape != (self.m,):
            raise ValueError("telemetry belongs to a different fleet/channel schema")
        if available_us < sample.emit_us or available_us < self.clock_us:
            raise ValueError("cannot backdate availability or receive before emission")
        heapq.heappush(self.pending, (available_us, next(self.counter), sample))

    def advance(self, now_us):
        now_us = _integer(now_us, "now_us")
        if now_us < self.clock_us:
            raise ValueError("report clock cannot move backwards")
        while self.pending and self.pending[0][0] <= now_us:
            available_us, _, sample = heapq.heappop(self.pending)
            v = sample.vehicle_id
            if sample.sequence <= self.last_sequence[v]:
                self.stale_messages += 1
                continue
            self.last_sequence[v] = sample.sequence
            mask = sample.valid
            self.values[v, mask] = np.stack([sample.snr_db, sample.rss_dbm, sample.doppler_hz], axis=-1)[mask]
            self.valid[v, mask] = True
            self.source[v, mask] = sample.source_slot
            self.available[v, mask] = available_us
            self.revision += 1
        self.clock_us = now_us

    def aggregate(self, now_us):
        now_us = _integer(now_us, "now_us")
        if now_us != self.clock_us:
            raise ValueError("advance report availability before taking a snapshot")
        features = np.zeros((self.m, 4), np.float32)
        features[:, 2] = self.bandwidth
        lower = np.full(self.m, -1, np.int64)
        upper = lower.copy()
        available = np.zeros(self.m, np.int64)
        for channel in range(self.m):
            valid = self.valid[:, channel]
            if valid.any():
                fields = self.values[valid, channel]
                features[channel, :2] = np.quantile(fields[:, :2], .1, axis=0, method="linear")
                features[channel, 3] = np.clip(1 - fields[:, 2].max() / self.maximum_doppler_hz, 0, 1)
                lower[channel], upper[channel] = self.source[valid, channel].min(), self.source[valid, channel].max()
                available[channel] = self.available[valid, channel].max()
        return Aggregation(features, lower, upper, available, now_us, self.revision)


@dataclass(frozen=True)
class HistoryPoint:
    grid_slot: int
    boundary_us: int
    aggregation_available_us: int
    aggregation: Aggregation


class CausalHistory:
    def __init__(self, bandwidth_mhz):
        features = np.zeros((len(bandwidth_mhz), 4), np.float32)
        features[:, 2] = bandwidth_mhz
        missing = np.full(len(bandwidth_mhz), -1, np.int64)
        self.latest = Aggregation(features, missing, missing, np.zeros(len(missing), np.int64), 0, 0)
        self.latest_available_us = self.last_boundary_us = 0
        self.records = deque(maxlen=HISTORY_STEPS)
        self.pending = []
        self.counter = itertools.count()
        self.stale_aggregations = 0

    def schedule_aggregation(self, aggregation, available_us):
        available_us = _integer(available_us, "available_us")
        if aggregation.features.shape != self.latest.features.shape:
            raise ValueError("aggregation channel dimension changed")
        if available_us < aggregation.snapshot_us or available_us < self.last_boundary_us:
            raise ValueError("aggregation completion cannot be backdated")
        heapq.heappush(self.pending, (available_us, next(self.counter), aggregation))

    def append(self, boundary_us):
        boundary_us = _integer(boundary_us, "boundary_us")
        if boundary_us != self.last_boundary_us + GRID_US:
            raise ValueError("history requires consecutive 1ms boundaries")
        while self.pending and self.pending[0][0] <= boundary_us:
            available, _, result = heapq.heappop(self.pending)
            if (result.snapshot_us, result.revision) < (self.latest.snapshot_us, self.latest.revision):
                self.stale_aggregations += 1
                continue
            self.latest, self.latest_available_us = result, available
        if np.any(self.latest.source_upper >= boundary_us // GRID_US):
            raise ValueError("history contains future truth")
        point = HistoryPoint(boundary_us // GRID_US - 1, boundary_us, self.latest_available_us, self.latest)
        self.records.append(point)
        self.last_boundary_us = boundary_us
        return point

    def window(self, server_start_us):
        boundary_us = _integer(server_start_us, "server_start_us") // GRID_US * GRID_US
        if boundary_us != self.last_boundary_us or len(self.records) != HISTORY_STEPS:
            raise ValueError("complete current 200ms window unavailable")
        value = np.stack([p.aggregation.features for p in self.records])
        value.setflags(write=False)
        return value


class IdealFeatureStream:
    """Shared offline input semantics. Delay options test causality, not full FIFO MAC."""
    def __init__(self, vehicles, bandwidth_mhz, maximum_doppler_hz, report_delay_us=0, aggregation_delay_us=0,
                 *, input_branch="stress"):
        self.cache = ReportCache(vehicles, bandwidth_mhz, maximum_doppler_hz)
        self.history = CausalHistory(bandwidth_mhz)
        self.report_delay_us = _integer(report_delay_us, "report_delay_us")
        self.aggregation_delay_us = _integer(aggregation_delay_us, "aggregation_delay_us")
        self.last_requested_revision = 0
        self.sample_period_us = history_semantics(input_branch)["telemetry_period_us"]

    def step(self, row, source_slot):
        source_slot = _integer(source_slot, "source_slot")
        if source_slot != self.history.last_boundary_us // GRID_US:
            raise ValueError("feature stream requires consecutive completed slots")
        boundary_us = (source_slot + 1) * GRID_US
        if boundary_us % self.sample_period_us == 0:
            for sample in measurement_samples(row, source_slot, boundary_us, period_us=self.sample_period_us):
                self.cache.enqueue(sample, boundary_us + self.report_delay_us)
        self.cache.advance(boundary_us)
        if self.cache.revision != self.last_requested_revision:
            aggregation = self.cache.aggregate(boundary_us)
            self.history.schedule_aggregation(aggregation, boundary_us + self.aggregation_delay_us)
            self.last_requested_revision = self.cache.revision
        return self.history.append(boundary_us)
