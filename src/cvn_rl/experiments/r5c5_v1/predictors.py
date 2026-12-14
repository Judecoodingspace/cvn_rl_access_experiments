"""Strict R5-C5 predictor identities and causal, batch-one deployment calls."""
from __future__ import annotations

from pathlib import Path
import re
import numpy as np

from . import protocol
from .history import FEATURES, history_semantics


def checked_device(request):
    import torch
    if request == "cpu":
        return torch.device(request)
    if not isinstance(request, str) or not re.fullmatch(r"cuda:[0-9]+", request):
        raise ValueError("explicit resolved device required; no auto/fallback")
    try:
        index = int(request.split(":")[1])
    except ValueError as error:
        raise ValueError("invalid CUDA device") from error
    if not torch.cuda.is_available() or not 0 <= index < torch.cuda.device_count():
        raise ValueError("resolved CUDA device unavailable; no fallback")
    return torch.device(request)


def architecture(channels, recipe):
    from cvn_rl.predictors.attention_lstm import AttentionLSTMDQIPredictor
    return AttentionLSTMDQIPredictor(input_size=4 * channels, output_size=channels,
                                    **{k: recipe[k] for k in ("hidden_size", "attention_size", "num_layers", "dropout")})


def validate_preprocessing(pre, channels, input_branch="stress"):
    if pre.get("hash") != protocol.digest({k: v for k, v in pre.items() if k != "hash"}):
        raise ValueError("preprocessing content/hash mismatch")
    if (pre.get("feature_names") != list(FEATURES) or pre.get("input_dim") != 4 * channels
            or pre.get("fit_split") != "train_only"
            or pre.get("history_semantics_hash") != protocol.digest(history_semantics(input_branch))):
        raise ValueError("preprocessing/history schema mismatch")
    mean, std = (np.asarray(pre[k], dtype=np.float32) for k in ("mean", "std"))
    reference = pre.get("r_ref_mbps", 0.)
    if (mean.shape != (4 * channels,) or std.shape != mean.shape or not np.isfinite(mean).all()
            or not np.isfinite(std).all() or np.any(std <= 0)
            or not np.isfinite(reference) or reference <= 0):
        raise ValueError("invalid preprocessing values")
    return mean, std


def parameter_hash(model):
    import hashlib
    result = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        array = tensor.detach().cpu().numpy()
        result.update(name.encode())
        result.update(str(array.dtype).encode())
        result.update(str(array.shape).encode())
        result.update(array.tobytes())
    return result.hexdigest()


def cutoff(origin, source):
    if (type(origin) is not int or type(source) is not int or origin < 200
            or source < -1 or source >= origin):
        raise ValueError("history source must precede causal forecast origin")


class FrozenDQI:
    def __init__(self, directory, entry, channels, data_spec_hash, preprocessing_hash,
                 *, input_branch="stress", device="cpu", allow_pilot=False):
        import torch
        folder = Path(directory)
        meta = protocol.read_json(folder / "model_meta.json")
        if meta.get("identity_hash") != protocol.digest({k: v for k, v in meta.items() if k != "identity_hash"}):
            raise ValueError("model metadata identity mismatch")
        expected = {"kind": "r5c5_dqi_v1", "channels": channels, "input_dim": 4 * channels,
                    "output_dim": channels, "history_steps": 200, "flatten_order": "channel_then_feature",
                    "input_branch": input_branch, "history_semantics": history_semantics(input_branch), "target": entry["dqi_target"],
                    "recipe": entry["predictor_recipe"], "data_spec_hash": data_spec_hash,
                    "preprocessing_hash": preprocessing_hash, "model_selection": "validation_mse_only"}
        for key, value in expected.items():
            if meta.get(key) != value:
                raise ValueError(f"predictor compatibility mismatch: {key}")
        if meta.get("stage") not in {"pilot", "formal"} or meta.get("research_evidence") != (meta["stage"] == "formal"):
            raise ValueError("invalid predictor evidence/stage")
        if meta["stage"] == "pilot" and not allow_pilot:
            raise ValueError("pilot checkpoint cannot be used as formal predictor")
        if protocol.file_hash(folder / "model.pt") != meta.get("weights_sha256"):
            raise ValueError("predictor weights hash mismatch")
        self.mean, self.std = validate_preprocessing(meta["preprocessing"], channels, input_branch)
        if meta["preprocessing"]["hash"] != preprocessing_hash:
            raise ValueError("predictor preprocessing hash mismatch")
        self.device = checked_device(device)
        self.model = architecture(channels, entry["predictor_recipe"]).to(self.device)
        state = torch.load(folder / "model.pt", map_location=self.device, weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        if parameter_hash(self.model) != meta["parameter_hash"]:
            raise ValueError("loaded predictor parameter hash mismatch")
        self.channels, self.meta = channels, meta

    def predict(self, history, *, forecast_origin_slot, source_upper_slot):
        import torch
        cutoff(forecast_origin_slot, source_upper_slot)
        values = np.asarray(history)
        if values.shape != (200, self.channels, 4) or not np.isfinite(values).all():
            raise ValueError("finite [200,M,4] causal history required; no batch/padding")
        flat = values.astype(np.float32).reshape(200, 4 * self.channels)
        normalized = (flat - self.mean) / self.std
        with torch.inference_mode():
            output = self.model(torch.as_tensor(normalized[None], device=self.device))
        result = output.detach().cpu().numpy()[0].copy()
        if result.shape != (self.channels,) or not np.isfinite(result).all():
            raise ValueError("invalid DQI model output")
        return result


class FrozenOccupancy:
    """Reuse the authentic shared univariate model; no padding or N copies."""
    def __init__(self, entry, *, device="cpu"):
        import torch
        from cvn_rl.predictors.attention_lstm import AttentionLSTMIdlePredictor
        info = entry["occupancy"]
        self.meta = protocol.read_json(protocol.ROOT / info["metadata_path"])
        weights = protocol.ROOT / info["model_path"]
        actual = protocol.file_hash(weights)
        if actual != info["expected_sha256"] or self.meta.get("model_sha256") != actual:
            raise ValueError("occupancy weights hash mismatch")
        for key, value in {"input_size": 1, "output_size": 1, "history_window": 50,
                           "prediction_horizon_slots": 1, "input_source": "bs_true_idle_history",
                           "target_semantics": "idle_probability"}.items():
            if self.meta.get(key) != value:
                raise ValueError(f"occupancy metadata mismatch: {key}")
        self.device = checked_device(device)
        self.model = AttentionLSTMIdlePredictor(**{k: self.meta[k] for k in
            ("input_size", "output_size", "hidden_size", "attention_size", "num_layers", "dropout")}).to(self.device)
        self.model.load_state_dict(torch.load(weights, map_location=self.device, weights_only=True), strict=True)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def predict(self, history, *, forecast_origin_slot, source_upper_slot):
        import torch
        if (type(forecast_origin_slot) is not int or forecast_origin_slot < 50
                or type(source_upper_slot) is not int or not -1 <= source_upper_slot < forecast_origin_slot):
            raise ValueError("occupancy history source must precede forecast origin")
        values = np.asarray(history)
        if (values.ndim != 2 or values.shape[0] != 50 or values.shape[1] not in protocol.MODEL_CHANNELS
                or not np.isfinite(values).all() or np.any((values < 0) | (values > 1))):
            raise ValueError("occupancy needs finite [50,M] idle history in [0,1]")
        x = np.array(values.T[:, :, None], dtype=np.float32, copy=True)
        with torch.inference_mode():
            output = self.model(torch.as_tensor(x, device=self.device))
        return output.detach().cpu().numpy()[:, 0].copy()
