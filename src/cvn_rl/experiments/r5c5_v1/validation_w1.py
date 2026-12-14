"""W1 reference/partition check and sampled native-RSS diagnostic, not preflight."""
from __future__ import annotations

import gc
import threading
import time

import numpy as np
import psutil

from cvn_rl.simulation.revision_physics import generate
from . import protocol
from .physics_stream import StreamDigest, StreamingPhysics, physical_entry


def check(value):
    entry = value["entry"]
    p = physical_entry(entry, 10)
    reference = generate(p, 91000, 317, 3, "w1_reference", 100)
    partitions = []
    for chunk_size in (7, 37, 256):
        chunks = list(StreamingPhysics(p, 91000, 317, 3, "w1_reference", 100, chunk_size))
        arrays = {name: np.concatenate([c.arrays[name] for c in chunks]) for name in reference.arrays}
        for name, expected in reference.arrays.items():
            if arrays[name].dtype != expected.dtype or not np.array_equal(arrays[name], expected):
                raise AssertionError(f"shared physical equivalence failed: {name}, chunk={chunk_size}")
        partitions.append(chunk_size)
        del chunks, arrays
    field_count = len(reference.arrays)
    del reference
    gc.collect()
    process = psutil.Process()
    baseline = process.memory_info().rss
    peak = [baseline]
    stopped = threading.Event()

    def poll():
        while not stopped.wait(.01):
            peak[0] = max(peak[0], process.memory_info().rss)

    watcher = threading.Thread(target=poll, daemon=True)
    watcher.start()
    started = time.perf_counter()
    stream = StreamingPhysics(physical_entry(entry, 40), 91001, 4096, 50, "w1_largest_shape", 0,
                              entry["storage"]["chunk_slots"])
    digest = StreamDigest(stream.total)
    chunks = 0
    try:
        for chunk in stream:
            digest.update(chunk)
            chunks += 1
            peak[0] = max(peak[0], process.memory_info().rss)
        physical_hash = digest.finalize()["sha256"]
    finally:
        stopped.set()
        watcher.join()
    result = {"level": "W1_only", "w1_checks_passed": True, "preflight_passed": False,
              "formal_training_started": False, "reference": {"fields": field_count,
               "slots_including_tail": 417, "vehicles": 3, "channels": 10,
               "partitions": partitions, "comparison": "bitwise_array_and_dtype_equal"},
              "memory_diagnostic": {"slots": 4096, "vehicles": 50, "channels": 40,
               "chunk_slots": entry["storage"]["chunk_slots"], "chunks": chunks,
               "rss_baseline_bytes": baseline, "sampled_peak_rss_bytes": peak[0],
               "sampled_increment_bytes": peak[0] - baseline, "sample_interval_ms": 10,
               "may_miss_short_peaks": True, "wall_seconds": time.perf_counter() - started,
               "physical_stream_hash": physical_hash},
              "not_run": ["full_formal_trajectory_budget", "gpu_models", "server_fifo_worker",
                          "mac_packet_rl", "deployment_timing", "scientific_preflight"]}
    root = protocol.output_root(entry)
    protocol.write_json(root / "w1_validation.json", result, root)
    return result
