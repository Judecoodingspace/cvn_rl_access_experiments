"""Exact reference comparison and partition invariance at propagation/CAM boundaries."""
import copy
import numpy as np
import pytest

from cvn_rl.simulation.revision_physics import generate
from cvn_rl.experiments.r5c5_v1.protocol import CONFIG, ROOT, read_json
from cvn_rl.experiments.r5c5_v1.physics_stream import PhysicalChunk, StreamDigest, StreamingPhysics, physical_entry


def joined(stream):
    chunks = list(stream)  # Small test only; production never materializes all truth.
    return {name: np.concatenate([chunk.arrays[name] for chunk in chunks]) for name in chunks[0].arrays}


@pytest.mark.parametrize("chunk_size", [1, 7, 37, 256])
@pytest.mark.parametrize("regime,channels,vehicles", [
    ("competitive", 10, 3), ("abundant", 15, 5), ("competitive", 20, 4),
    ("competitive", 30, 6), ("competitive", 40, 50), ("abundant", 45, 30),
])
def test_all_27_fields_bitwise_equal_shared_generator(chunk_size, regime, channels, vehicles):
    entry = physical_entry(read_json(ROOT / CONFIG), channels, regime)
    reference = generate(entry, 7, 317, vehicles, "equivalence", 100)
    arrays = joined(StreamingPhysics(entry, 7, 317, vehicles, "equivalence", 100, chunk_size))
    assert set(arrays) == set(reference.arrays)
    for name in reference.arrays:
        assert arrays[name].dtype == reference.arrays[name].dtype
        np.testing.assert_array_equal(arrays[name], reference.arrays[name], err_msg=name)


@pytest.mark.parametrize("distribution", ["gaussian", "uniform"])
def test_cam_delay_error_and_gain_error_state_cross_chunks(distribution):
    entry = physical_entry(read_json(ROOT / CONFIG), 10)
    entry["physics"].update(position_error_std_m=.3, additional_report_delay_slots=7,
                            position_error_distribution=distribution, estimated_gain_error_std_db=.4,
                            report_probability=.7)
    reference = generate(entry, 8, 307, 4, "diagnostic", 30)
    arrays = joined(StreamingPhysics(entry, 8, 307, 4, "diagnostic", 30, 13))
    for name in arrays:
        np.testing.assert_array_equal(arrays[name], reference.arrays[name], err_msg=name)


def test_speed_schedule_and_per_link_state_match_reference():
    entry = physical_entry(read_json(ROOT / CONFIG), 10)
    entry["physics"]["speed_schedule"] = [{"start_slot": 33, "speed_kmh": 90.}, {"start_slot": 71, "speed_kmh": 20.}]
    entry["physics"]["link_overrides"] = {"vt_pu": {"small_scale_fading": "rayleigh"}, "pu_vt": {"small_scale_fading": "none"}}
    reference = generate(entry, 9, 137, 3, "diagnostic", 30)
    arrays = joined(StreamingPhysics(entry, 9, 137, 3, "diagnostic", 30, 17))
    for name in arrays:
        np.testing.assert_array_equal(arrays[name], reference.arrays[name], err_msg=name)


def test_digest_and_prefix_do_not_depend_on_partition_or_requested_total():
    entry = physical_entry(read_json(ROOT / CONFIG), 10)
    hashes = []
    for chunk_size in (11, 64, 256):
        stream = StreamingPhysics(entry, 5, 317, 3, "hash", 100, chunk_size)
        digest = StreamDigest(stream.total)
        for chunk in stream:
            digest.update(chunk)
        hashes.append(digest.finalize())
    assert hashes[0] == hashes[1] == hashes[2]
    small = joined(StreamingPhysics(entry, 5, 100, 3, "prefix", 0, 7))
    large = joined(StreamingPhysics(entry, 5, 170, 3, "prefix", 0, 17))
    for name in small:
        np.testing.assert_array_equal(small[name], large[name][:100], err_msg=name)


def test_digest_rejects_missing_added_fields_and_incomplete_stream():
    entry = physical_entry(read_json(ROOT / CONFIG), 10)
    stream = StreamingPhysics(entry, 5, 20, 3, "guards", 0, 10)
    first, second = next(stream), next(stream)
    digest = StreamDigest(20)
    digest.update(first)
    with pytest.raises(ValueError, match="incomplete"):
        digest.finalize()
    changed = copy.copy(second.arrays)
    changed["fake_field"] = np.zeros(10)
    with pytest.raises(ValueError, match="fields"):
        digest.update(PhysicalChunk(second.start_slot, changed))
    with pytest.raises(ValueError, match="chunk"):
        stream.read_chunk(11)
