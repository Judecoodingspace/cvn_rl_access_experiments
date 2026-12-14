"""Ordered state contract, independent of legacy feature-width defaults."""
from __future__ import annotations

import hashlib
import json

VERSION = "r5c5_state_v1"
CHANNEL_FIELDS = (
    "delta", "fresh_dqi", "theta", "current_cqi", "current_channel",
    "previous_channel_load", "power_cap", "dqi_age",
)
SCALAR_FIELDS = (
    "dwell_remaining", "blackout_remaining", "queue_occupancy", "hol_age",
    "vehicle_context", "dqi_available", "prediction_available", "cap_available",
    "cap_age", "theta_age", "backoff_remaining", "mac_failures",
    "last_mac_result", "request_active", "request_elapsed",
)
NORMALIZATION = {
    "delta": "local_sensing_binary",
    "fresh_dqi": "received_dqi_with_source_age_freshness",
    "theta": "received_idle_probability",
    "current_cqi": "clip_previous_local_rate_over_train_Rref_0_1",
    "current_channel": "last_valid_request_one_hot",
    "previous_channel_load": "local_previous_slot_conflict_proxy_not_global_counts",
    "power_cap": "received_cap_over_pmax",
    "dqi_age": "clip_age_ms_over_1000_0_1",
    "dwell_remaining": "zero_in_v1",
    "blackout_remaining": "zero_in_v1",
    "queue_occupancy": "queue_packets_over_10",
    "hol_age": "clip_age_ms_over_1000_0_1",
    "vehicle_context": "registered_index_plus_half_over_N",
    "dqi_available": "received_message_flag",
    "prediction_available": "received_message_flag",
    "cap_available": "received_message_flag",
    "cap_age": "clip_encoded_generation_age_ms_over_1000_0_1",
    "theta_age": "clip_encoded_forecast_age_ms_over_1000_0_1",
    "backoff_remaining": "remaining_over_31",
    "mac_failures": "clip_cycle_failures_over_4_0_1",
    "last_mac_result": "failure_minus1_none0_grant_plus1",
    "request_active": "cycle_active_binary",
    "request_elapsed": "clip_elapsed_ms_over_10_0_1",
}


def state_spec(num_channels: int) -> dict:
    if type(num_channels) is not int or num_channels <= 0:
        raise ValueError("num_channels must be a positive integer")
    fields = []
    offset = 0
    for name in CHANNEL_FIELDS + SCALAR_FIELDS:
        width = num_channels if name in CHANNEL_FIELDS else 1
        fields.append({"name": name, "start": offset, "stop": offset + width,
                       "width": width, "normalization": NORMALIZATION[name]})
        offset += width
    value = {"version": VERSION, "num_channels": num_channels, "dtype": "float32",
             "fields": fields, "input_dim": offset, "num_actions": 1 + 2 * num_channels}
    value["schema_hash"] = hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()
    return value


def feature_slices(num_channels: int) -> dict[str, slice]:
    return {f["name"]: slice(f["start"], f["stop"]) for f in state_spec(num_channels)["fields"]}
