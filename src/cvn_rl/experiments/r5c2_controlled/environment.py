"""Old 66-column environment, plus only the new neutral DQI control."""
from copy import deepcopy
from cvn_rl.simulation.multi_env import MultiVehicleAccessEnv
from cvn_rl.simulation.state_builder import feature_slices,feature_width
from .protocol import legacy_config,STATE_A,SOURCE_FAMILY


class ProtocolAEnv(MultiVehicleAccessEnv):
    def __init__(self,trace,group="F",config=None):
        if group not in ("F","P"): raise ValueError("unknown group")
        cfg=deepcopy(config or legacy_config(trace.num_vehicles))
        if cfg["underlay_rate_model"]!="legacy_v1" or cfg["action_mask_thresholds"]!={
            "sensing_idle_min":.5,"overlay_theta_min":.35,"underlay_power_cap_min":.2,"underlay_theta_min":.2}:
            raise ValueError("protocol A service/mask changed")
        if cfg.get("r5c2_protocol_version") or cfg["state_features"]!=STATE_A or sum(feature_width(k,10) for k in cfg["state_features"])!=66:
            raise ValueError("wrong legacy observation semantics")
        if trace.num_vehicles!=10 or trace.num_channels!=10 or trace.quality_lookahead_mbps.size:
            raise ValueError("observation-only N10/M10 trace required")
        if trace.dqi_metadata.get("protocol_A_raw_source")!=SOURCE_FAMILY:
            raise ValueError("unverified or other trace source")
        cfg["module_variant"]="full" if group=="F" else "no_dqi"
        self.group=group
        super().__init__(trace,cfg)

    def _observations(self):
        obs=super()._observations()
        if obs.shape[1]!=66: raise ValueError("legacy width changed")
        if self.group=="P":
            fields=feature_slices(10,self.state_features)
            obs[:,fields["fresh_dqi"]]=.5; obs[:,fields["dqi_age"]]=0.; obs[:,fields["dqi_available"]]=0.
        return obs
