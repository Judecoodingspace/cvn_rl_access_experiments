"""Bounded physical chunks with the shared generator's exact RNG draw order.

Legacy cap/estimated-gain fields are reference-world diagnostics, not delivered VT
guidance. The later server/MAC adapters must compute caps from received CAMs.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib

import numpy as np
from scipy.special import j0

from cvn_rl.simulation.revision_physics import C_LIGHT, dbm_to_mw, pathloss, radial_speed, rate_mbps
from cvn_rl.simulation.revision_physics_spec import digest, validate_physics


def physical_entry(entry: dict, channels: int, regime: str = "competitive") -> dict:
    traffic = entry["regimes"][regime]
    return {"physics": copy.deepcopy(entry["physics"]), "num_channels": channels,
            "slot_duration_ms": entry["slot_us"] / 1000,
            "traffic": {"family": entry["traffic_family"], "p01": traffic["p01"],
                        "p10": traffic["p10"], "sensing_pd": entry["sensing"]["pd"],
                        "sensing_pfa": entry["sensing"]["pfa"]},
            "packet_traffic": {"arrival_probability": traffic["arrival_probability"],
                               "queue_capacity_packets": entry["packets"]["queue_capacity"],
                               "packet_size_bits": entry["packets"]["size_bits"]}}


@dataclass(frozen=True)
class PhysicalChunk:
    start_slot: int
    arrays: dict[str, np.ndarray]

    @property
    def slots(self) -> int:
        return len(self.arrays["position_m"])


class _LinkState:
    def __init__(self, settings, endpoints, shadow_rng, fading_rng, dt):
        self.settings, self.endpoints = settings, endpoints
        self.shadow_rng, self.fading_rng = shadow_rng, fading_rng
        self.dt = dt
        self.shadow = self.fading = self.previous_velocity = None

    def generate(self, position, velocity):
        s = self.settings
        delta = position[:, :, None, :] - self.endpoints[None, None, :, :]
        d2 = np.linalg.norm(delta[..., :2], axis=-1)
        d3 = np.linalg.norm(delta, axis=-1)
        pl = pathloss(d2, d3, s)
        vr = np.sum(delta * velocity[:, :, None, :], axis=-1) / d3
        alpha = j0(2 * np.pi * np.abs(vr) * s["carrier_hz"] / C_LIGHT * self.dt)
        shadow = np.empty(d3.shape)
        fading = np.empty(d3.shape, dtype=complex)
        for i in range(len(position)):
            shape = d3.shape[1:]
            if self.shadow is None:
                self.shadow = self.shadow_rng.normal(0, s["shadow_sigma_db"], shape)
                self.fading = (self.fading_rng.normal(size=shape) + 1j * self.fading_rng.normal(size=shape)) / np.sqrt(2)
            else:
                distance_step = np.linalg.norm(self.previous_velocity, axis=-1) * self.dt
                ash = np.exp(-distance_step[:, None] / s["shadow_correlation_distance_m"])
                self.shadow = ash * self.shadow + np.sqrt(1 - ash**2) * self.shadow_rng.normal(0, s["shadow_sigma_db"], shape)
                z = (self.fading_rng.normal(size=shape) + 1j * self.fading_rng.normal(size=shape)) / np.sqrt(2)
                self.fading = alpha[i] * self.fading + np.sqrt(np.maximum(1 - alpha[i]**2, 0)) * z
            shadow[i], fading[i] = self.shadow, self.fading
            self.previous_velocity = velocity[i].copy()
        k = 10 ** (s["rician_k_db"] / 10)
        small = np.abs(np.sqrt(k / (k + 1)) + np.sqrt(1 / (k + 1)) * fading)**2
        family = s.get("small_scale_fading", "rician")
        if family == "rayleigh":
            small = np.abs(fading)**2
        elif family == "none":
            small = np.ones_like(small)
        return np.power(10., -(pl + shadow) / 10.) * small, pl


class StreamingPhysics:
    """Sequential single-owner stream. No chunk reinitializes a random stream."""
    def __init__(self, entry, seed, slots, vehicles, split, future_slots=0, chunk_slots=256):
        self.entry = copy.deepcopy(entry)
        self.s = self.entry["physics"]
        validate_physics(self.s)
        for value in (slots, vehicles, entry["num_channels"], chunk_slots):
            if type(value) is not int or value <= 0:
                raise ValueError("positive integer dimensions/chunk required")
        if type(future_slots) is not int or future_slots < 0 or entry["slot_duration_ms"] <= 0:
            raise ValueError("nonnegative future and positive slot duration required")
        if entry["traffic"]["family"] != "fixed_markov":
            raise ValueError("R5-C5 stream supports fixed_markov only; no fallback")
        self.seed, self.slots, self.future_slots, self.split = seed, slots, future_slots, split
        self.total = slots + future_slots
        self.n, self.m, self.chunk_slots = vehicles, entry["num_channels"], chunk_slots
        self.offset = 0
        self.dt = entry["slot_duration_ms"] / 1000
        self.rngs = [np.random.default_rng(x) for x in np.random.SeedSequence(seed).spawn(12)]
        self.initial = self.rngs[0].uniform(*self.s["initial_x_range_m"], size=vehicles)
        self.directions = (np.where(np.arange(vehicles) % 2 == 0, 1., -1.)
                           if self.s["direction_mode"] == "alternating" else np.ones(vehicles))
        self.bs = np.repeat(np.asarray(self.s["bs_position_m"])[None, :], self.m, axis=0)
        self.pu = np.stack([np.linspace(*self.s["pu_receiver_x_range_m"], self.m),
                            np.full(self.m, self.s["pu_receiver_y_m"]),
                            np.full(self.m, self.s["pu_receiver_height_m"])], axis=-1)
        endpoints = [self.bs, self.pu, self.pu + np.asarray(self.s["pu_transmitter_offset_m"])]
        self.links = [_LinkState({**self.s, **self.s.get("link_overrides", {}).get(name, {})}, endpoint,
                                  self.rngs[1 + 2 * i], self.rngs[2 + 2 * i], self.dt)
                      for i, (name, endpoint) in enumerate(zip(("vt_bs", "vt_pu", "pu_vt"), endpoints))]
        self.false_rng = np.random.default_rng(np.random.SeedSequence([seed, 102]))
        self.arrival_rng = np.random.default_rng(np.random.SeedSequence([seed, 100]))
        self.priority_rng = np.random.default_rng(np.random.SeedSequence([seed, 101]))
        self.gain_error_rng = np.random.default_rng(np.random.SeedSequence([seed, 103]))
        self.cam_samples = {}
        self.cap = self.cap_gain = self.busy = None
        self.displacement = np.float64(0.)
        self.spec_hash = digest({"physics": self.s, "traffic": entry["traffic"],
                                 "packet": entry["packet_traffic"], "vehicles": vehicles,
                                 "channels": self.m, "slot": entry["slot_duration_ms"]})

    def __iter__(self):
        return self

    def __next__(self):
        if self.offset == self.total:
            raise StopIteration
        return self.read_chunk()

    def _movement(self, times):
        s = self.s
        speed = np.full(len(times), s["speed_kmh"] / 3.6)
        position = np.zeros((len(times), self.n, 3))
        velocity = np.zeros_like(position)
        if s.get("speed_schedule"):
            for row in s["speed_schedule"]:
                speed[times >= row["start_slot"]] = row["speed_kmh"] / 3.6
            displacement = np.empty(len(times))
            for i, value in enumerate(speed):
                displacement[i] = self.displacement
                self.displacement += value * self.entry["slot_duration_ms"] / 1000
            position[:, :, 0] = self.initial[None, :] + displacement[:, None] * self.directions
        else:
            # Preserve multiply-then-divide rounding, not times*(slot_ms/1000).
            t = times * self.entry["slot_duration_ms"] / 1000
            v = self.directions * s["speed_kmh"] / 3.6
            position[:, :, 0] = self.initial[None, :] + t[:, None] * v
        velocity[:, :, 0] = speed[:, None] * self.directions
        position[:, :, 1], position[:, :, 2] = s["road_y_m"], s["vt_height_m"]
        return position, velocity

    def read_chunk(self, size=None):
        size = self.chunk_slots if size is None else size
        if type(size) is not int or not 0 < size <= self.chunk_slots:
            raise ValueError("read size must fit declared memory-bounded chunk")
        if self.offset >= self.total:
            raise StopIteration
        start = self.offset
        stop = min(start + size, self.total)
        times = np.arange(start, stop)  # Same platform integer dtype as shared generator.
        position, velocity = self._movement(times)
        gain_bs, pl_bs = self.links[0].generate(position, velocity)
        gain_pu, pl_pu = self.links[1].generate(position, velocity)
        gain_ptx, _ = self.links[2].generate(position, velocity)
        bw = np.broadcast_to(np.resize(np.asarray(self.s["bandwidth_mhz"]), self.m), (len(times), self.m)).copy()
        noise = dbm_to_mw(self.s["thermal_noise_dbm_hz"] + self.s["receiver_noise_figure_db"]) * bw * 1e6
        rx = self.s["p_ref_mw"] * gain_bs
        snr = 10 * np.log10(rx / noise[:, None, :])
        rss = 10 * np.log10(rx)
        rates = rate_mbps(gain_bs, self.s["p_ref_mw"], bw[:, None, :], noise[:, None, :])
        vr = radial_speed(position, velocity, self.s["bs_position_m"])
        doppler = np.broadcast_to((np.abs(vr) * self.s["carrier_hz"] / C_LIGHT)[:, :, None], gain_bs.shape).copy()
        reports = self.rngs[7].random(gain_bs.shape) < self.s["report_probability"]
        maximum = np.max(np.where(reports, doppler, -np.inf), axis=1)
        rho = np.clip(1 - maximum / (self.s["reference_max_speed_kmh"] / 3.6 * self.s["carrier_hz"] / C_LIGHT), 0, 1)
        rho = np.where(np.any(reports, axis=1), rho, 0.)
        if self.s.get("position_error_distribution", "gaussian") == "uniform":
            bound = np.sqrt(3) * self.s["position_error_std_m"]
            error = self.rngs[8].uniform(-bound, bound, position.shape)
        else:
            error = self.rngs[8].normal(0, self.s["position_error_std_m"], position.shape)
        gain_error = None
        if self.s.get("estimated_gain_error_std_db", 0) > 0:
            gain_error = self.gain_error_rng.normal(0, self.s["estimated_gain_error_std_db"], gain_bs.shape)
        cam = np.maximum((times - self.s["additional_report_delay_slots"]) // self.s["cam_update_slots"] * self.s["cam_update_slots"], 0)
        reported = np.empty_like(position)
        errors_at_cam = np.ones_like(gain_bs)
        for i, t in enumerate(times):
            if t % self.s["cam_update_slots"] == 0:
                p = position[i] + error[i]
                p[:, 2] = self.s["vt_height_m"]
                self.cam_samples[int(t)] = (p.copy(), None if gain_error is None else gain_error[i].copy())
            p, g = self.cam_samples[int(cam[i])]
            reported[i] = p
            if g is not None:
                errors_at_cam[i] = 10 ** (g / 10)
        dd = reported[:, :, None, :] - self.pu[None, None, :, :]
        estimator = {**self.s, "pathloss": self.s.get("estimator_pathloss", self.s["pathloss"])}
        estimated = np.power(10., -pathloss(np.linalg.norm(dd[..., :2], axis=-1), np.linalg.norm(dd, axis=-1), estimator) / 10.)
        estimated *= 10 ** (self.s["estimated_gain_bias_db"] / 10)
        if gain_error is not None:
            estimated *= errors_at_cam
        tolerance = np.full((len(times), self.m), dbm_to_mw(self.s["pu_tolerance_dbm"]))
        cap_source = times // self.s["cap_update_slots"] * self.s["cap_update_slots"]
        cap = np.empty_like(estimated)
        received_gain = np.empty_like(estimated)
        for i, t in enumerate(times):
            if t % self.s["cap_update_slots"] == 0:
                self.cap = np.minimum(self.s["p_max_mw"], tolerance[i, None, :] / (self.s["protection_margin"] * estimated[i]))
                self.cap_gain = estimated[i].copy()
            cap[i], received_gain[i] = self.cap, self.cap_gain
        traffic = self.entry["traffic"]
        occupancy = np.empty((len(times), self.m), dtype=bool)
        for i in range(len(times)):
            if self.busy is None:
                self.busy = self.rngs[9].random(self.m) < traffic["p01"] / max(traffic["p01"] + traffic["p10"], 1e-9)
            else:
                self.busy = np.where(self.busy, self.rngs[9].random(self.m) >= traffic["p10"], self.rngs[9].random(self.m) < traffic["p01"])
            occupancy[i] = self.busy
        sensing = np.where(occupancy[:, None, :], self.rngs[10].random(gain_bs.shape) >= traffic["sensing_pd"],
                           self.false_rng.random(gain_bs.shape) >= traffic["sensing_pfa"]).astype(float)
        arrays = dict(position_m=position, velocity_m_s=velocity, reported_position_m=reported,
                      report_mask=reports, doppler_hz=doppler, rho=rho, gain_bs_true=gain_bs,
                      gain_pu_true=gain_pu, gain_pu_estimated=received_gain, pl_bs_db=pl_bs, pl_pu_db=pl_pu,
                      cam_source_slot=cam, cap_source_slot=cap_source, cap_mw=cap, power_cap=cap / self.s["p_max_mw"],
                      rate_mbps=rates, snr_db=snr, rss_dbm=rss, bandwidth_mhz=bw, noise_mw=noise,
                      pu_tolerance_mw=tolerance, pu_to_vt_interference_mw=self.s["pu_tx_power_mw"] * gain_ptx,
                      pu_desired_signal_mw=np.full((len(times), self.m), dbm_to_mw(self.s["pu_desired_rx_power_dbm"])),
                      occupancy=occupancy, sensing_idle=sensing,
                      arrivals=self.arrival_rng.random((len(times), self.n)) < self.entry["packet_traffic"]["arrival_probability"],
                      contention_priority=self.priority_rng.random(gain_bs.shape))
        self.offset = stop
        current_cam = int(cam[-1])
        self.cam_samples = {key: value for key, value in self.cam_samples.items() if key >= current_cam}
        return PhysicalChunk(start, arrays)


class StreamDigest:
    """Per-array SHA-256 independent of chunk boundaries, distinct from legacy hash."""
    def __init__(self, total_slots):
        self.total_slots = total_slots
        self.offset = 0
        self.hashes, self.headers = {}, {}

    def update(self, chunk):
        if chunk.start_slot != self.offset or self.offset + chunk.slots > self.total_slots:
            raise ValueError("noncontiguous physical digest")
        if self.offset and set(chunk.arrays) != set(self.hashes):
            raise ValueError("physical array fields changed")
        for name, value in sorted(chunk.arrays.items()):
            header = {"shape": [self.total_slots, *value.shape[1:]], "dtype": str(value.dtype)}
            if name not in self.hashes:
                self.headers[name] = header
                self.hashes[name] = hashlib.sha256()
                self.hashes[name].update(digest(header).encode())
            if header != self.headers[name] or len(value) != chunk.slots:
                raise ValueError("array shape/dtype changed during stream")
            self.hashes[name].update(np.ascontiguousarray(value).view(np.uint8))
        if set(chunk.arrays) != set(self.hashes):
            raise ValueError("physical array fields changed")
        self.offset += chunk.slots

    def finalize(self):
        if self.offset != self.total_slots:
            raise ValueError("physical digest incomplete")
        fields = {name: {**self.headers[name], "sha256": h.hexdigest()} for name, h in sorted(self.hashes.items())}
        return {"schema": "physical_stream_per_array_v1", "fields": fields, "sha256": digest(fields)}
