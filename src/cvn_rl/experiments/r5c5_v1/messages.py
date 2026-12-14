"""Actual little-endian float32 wire format; audit fields are not payload."""
from __future__ import annotations

from dataclasses import dataclass
import struct
import numpy as np

BS_ID = 65535
KINDS = {"cam": 1, "telemetry": 2, "dqi": 3, "theta": 4, "cap": 5}
HEADER = struct.Struct("<HIIH")


@dataclass(frozen=True)
class WireMessage:
    kind: str
    sequence: int
    timestamp_us: int
    sender_id: int
    data: bytes

    @property
    def bits(self):
        return len(self.data) * 8


def encode(kind, sequence, timestamp_us, sender_id, channels, **fields):
    if kind not in KINDS or type(channels) is not int or channels <= 0:
        raise ValueError("known message type and positive channel count required")
    for value, upper in ((sequence, 2**32), (timestamp_us, 2**32), (sender_id, 2**16)):
        if type(value) is not int or not 0 <= value < upper:
            raise ValueError("wire header overflow or invalid type")
    names = {"cam": ("position",), "telemetry": ("snr", "rss", "doppler", "valid"),
             "dqi": ("raw", "rho"), "theta": ("theta",), "cap": ("cap",)}[kind]
    if set(fields) != set(names):
        raise ValueError("missing/extra wire payload fields")
    floats = []
    for name in names:
        if name == "valid":
            continue
        array = np.asarray(fields[name], dtype=np.float32)
        if array.shape != ((3,) if kind == "cam" else (channels,)):
            raise ValueError("wire payload dimension mismatch")
        valid = np.asarray(fields["valid"], dtype=bool) if kind == "telemetry" else np.ones(array.shape, bool)
        if valid.shape != array.shape or not np.isfinite(array[valid]).all():
            raise ValueError("nonfinite valid wire payload")
        floats.append(array)
    payload = np.concatenate(floats).astype("<f4").tobytes()
    if kind == "telemetry":
        if np.any(np.asarray(fields["doppler"])[valid] < 0):
            raise ValueError("negative Doppler magnitude")
        payload += np.packbits(valid, bitorder="little").tobytes()
    data = HEADER.pack(KINDS[kind], sequence, timestamp_us, sender_id) + payload
    return WireMessage(kind, sequence, timestamp_us, sender_id, data)


def decode(data, channels):
    if not isinstance(data, bytes) or len(data) < HEADER.size:
        raise ValueError("invalid encoded control message")
    code, sequence, timestamp, sender = HEADER.unpack_from(data)
    kinds = {v: k for k, v in KINDS.items()}
    if code not in kinds:
        raise ValueError("unknown wire message type")
    kind = kinds[code]
    count = {"cam": 3, "telemetry": 3 * channels, "dqi": 2 * channels, "theta": channels, "cap": channels}[kind]
    mask_bytes = (channels + 7) // 8 if kind == "telemetry" else 0
    if len(data) != HEADER.size + 4 * count + mask_bytes:
        raise ValueError("encoded control message length mismatch")
    values = np.frombuffer(data, dtype="<f4", count=count, offset=HEADER.size).copy()
    names = {"cam": ["position"], "telemetry": ["snr", "rss", "doppler"],
             "dqi": ["raw", "rho"], "theta": ["theta"], "cap": ["cap"]}[kind]
    arrays = values.reshape(len(names), -1)
    fields = dict(zip(names, arrays))
    if kind == "telemetry":
        mask = np.unpackbits(np.frombuffer(data[-mask_bytes:], dtype=np.uint8), bitorder="little")
        if mask[channels:].any():
            raise ValueError("nonzero mask padding bits")
        fields["valid"] = mask[:channels].astype(bool)
        if any(not np.isfinite(fields[name][fields["valid"]]).all() for name in names):
            raise ValueError("nonfinite valid decoded telemetry")
        if np.any(fields["doppler"][fields["valid"]] < 0):
            raise ValueError("negative decoded Doppler")
    elif not np.isfinite(values).all():
        raise ValueError("nonfinite decoded guidance")
    return {"kind": kind, "sequence": sequence, "timestamp_us": timestamp, "sender_id": sender, **fields}

