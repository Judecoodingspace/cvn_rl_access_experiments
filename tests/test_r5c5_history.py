"""Causality, source anchors, immutable history and report availability."""
import numpy as np
import pytest

from cvn_rl.experiments.r5c5_v1.history import (
    Aggregation, CausalHistory, IdealFeatureStream, ReportCache, TelemetrySample, position_samples,
)


def row(value=1., vehicles=1, channels=2):
    return {"snr_db": np.full((vehicles, channels), value),
            "rss_dbm": np.full((vehicles, channels), -100 + value),
            "doppler_hz": np.full((vehicles, channels), 10.),
            "report_mask": np.ones((vehicles, channels), bool)}


def sample(sequence=1, source=9, value=1.):
    r = row(value)
    return TelemetrySample(0, sequence, source, (source + 1) * 1000,
                           r["snr_db"][0], r["rss_dbm"][0], r["doppler_hz"][0], r["report_mask"][0])


def test_200_grid_points_are_200ms_and_every_tenth_report_is_held():
    stream = IdealFeatureStream(1, [5, 10], 100)
    points = [stream.step(row(t + 1), t) for t in range(200)]
    assert points[8].aggregation.source_upper.tolist() == [-1, -1]
    assert points[9].aggregation.features[:, 0].tolist() == [10, 10]
    for t in range(10, 19):
        np.testing.assert_array_equal(points[t].aggregation.features, points[9].aggregation.features)
    assert stream.history.window(200250).shape == (200, 2, 4)
    assert stream.history.records[0].grid_slot == 0
    assert stream.history.records[-1].grid_slot == 199
    with pytest.raises(ValueError):
        stream.history.window(199000)


def test_late_report_and_computation_only_affect_future_grid_points():
    stream = IdealFeatureStream(1, [5, 10], 100, report_delay_us=3000, aggregation_delay_us=2000)
    points = [stream.step(row(20), t) for t in range(15)]
    frozen = [p.aggregation.features.copy() for p in points]
    assert points[13].aggregation.source_upper.tolist() == [-1, -1]
    assert points[14].aggregation.source_upper.tolist() == [9, 9]
    assert points[14].aggregation_available_us == 15000
    for t in range(15, 210):
        stream.step(row(90), t)
    for point, expected in zip(points, frozen):
        np.testing.assert_array_equal(point.aggregation.features, expected)
        with pytest.raises(ValueError):
            point.aggregation.features[0, 0] = 999


def test_future_truth_intervention_does_not_change_past_input():
    a, b = (IdealFeatureStream(1, [5, 10], 100) for _ in range(2))
    for t in range(220):
        pa = a.step(row(1), t)
        pb = b.step(row(1 if t < 200 else 500), t)
        if t < 200:
            np.testing.assert_array_equal(pa.aggregation.features, pb.aggregation.features)


def test_old_sequence_and_masked_channel_cannot_rewind_received_state():
    cache = ReportCache(1, [5, 10], 100)
    cache.enqueue(sample(2, 19, 20), 20000)
    cache.enqueue(sample(1, 9, 10), 21000)
    cache.advance(21000)
    assert cache.stale_messages == 1
    np.testing.assert_array_equal(cache.aggregate(21000).features[:, 0], [20, 20])
    r = row(30)
    r["report_mask"][0, 1] = False
    newer = TelemetrySample(0, 3, 29, 30000, r["snr_db"][0], r["rss_dbm"][0], r["doppler_hz"][0], r["report_mask"][0])
    cache.enqueue(newer, 30000)
    cache.advance(30000)
    result = cache.aggregate(30000)
    np.testing.assert_array_equal(result.features[:, 0], [30, 20])
    np.testing.assert_array_equal(result.source_upper, [29, 19])


def test_availability_and_future_source_guards():
    cache = ReportCache(1, [5, 10], 100)
    with pytest.raises(ValueError):
        cache.enqueue(sample(), 9000)
    cache.advance(20000)
    with pytest.raises(ValueError):
        cache.enqueue(sample(), 15000)
    with pytest.raises(ValueError):
        sample(source=9).__class__(0, 1, 9, 9000, [1, 1], [1, 1], [1, 1], [True, True])
    with pytest.raises(ValueError):
        Aggregation(np.zeros((2, 4)), [10, 10], [10, 10], [10000, 10000], 10000, 1)
    history = CausalHistory([5, 10])
    with pytest.raises(ValueError):
        history.append(2000)


def test_initial_position_is_only_registration_exception():
    values = np.array([[0., 20., 1.5]])
    registered = position_samples(values, 0, 0, True)
    assert registered[0].registered_initial
    regular = position_samples(values, 99, 100000)
    assert regular[0].source_slot == 99
    with pytest.raises(ValueError):
        position_samples(values, 100, 100000)
