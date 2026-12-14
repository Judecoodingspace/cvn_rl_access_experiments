"""Causal DQI cache only; do not replace legacy occupancy or physical arrays."""
from __future__ import annotations

import time
from dataclasses import replace
import numpy as np
from .data import raw_features
from .protocol import array_hash,digest,SOURCE_FAMILY

DQI_FIELDS={"dqi_predicted","fresh_dqi","dqi_age","dqi_validity_slots",
            "dqi_source_slot","dqi_input_cutoff_slot"}


def non_dqi_arrays(core):
    return {k:v for k,v in vars(core).items() if isinstance(v,np.ndarray) and k not in DQI_FIELDS}


def freshness(raw,age,rho,scale=1.,rule="exp"):
    raw,age,rho=np.broadcast_arrays(np.asarray(raw,float),np.asarray(age,float),np.asarray(rho,float))
    if scale<=0 or rule not in ("exp","linear","off") or np.any(age<0) or not all(np.isfinite(x).all() for x in (raw,age,rho)):
        raise ValueError("invalid cache rule/input")
    v=scale*(100.+900.*np.clip(rho,0,1)); expired=age>v
    if rule=="off": w=np.ones_like(age)
    elif rule=="exp": w=np.where(expired,0.,np.exp(-age/v))
    else: w=np.where(expired,0.,1-(1-np.exp(-1))*age/v)
    return raw*w,v,w,expired if rule!="off" else np.zeros_like(expired)


def cache_dqi(core,predictor,period=10,scale=1.,rule="exp"):
    if not isinstance(period,int) or period<=0 or core.quality_lookahead_mbps.size:
        raise ValueError("cache accepts observation-only cores and integer period")
    if core.dqi_metadata.get("protocol_A_raw_source")!=SOURCE_FAMILY:
        raise ValueError("core uses unverified or other source")
    if predictor.identity.get("source_family")!=SOURCE_FAMILY:
        raise ValueError("predictor uses another data source")
    before=array_hash(non_dqi_arrays(core)); s,m=core.slots,core.num_channels
    updates=np.arange(((200+period-1)//period)*period,s,period,dtype=int)
    features=raw_features(core)
    started=time.perf_counter();predictions=predictor.predict_windows(features,updates)
    inference_ms=(time.perf_counter()-started)*1000/max(len(updates),1)
    if predictions.shape!=(len(updates),m) or not np.isfinite(predictions).all() or np.any((predictions<0)|(predictions>1)):
        raise ValueError("invalid frozen predictions")
    raw=np.full((s,m),.5); age=np.zeros((s,m)); received=np.zeros((s,m)); source=np.full(s,-1,int)
    for i,u in enumerate(updates):
        stop=int(updates[i+1]) if i+1<len(updates) else s
        raw[u:stop]=predictions[i]; source[u:stop]=u
        received[u:stop]=core.cci[u-1]; age[u:stop]=np.arange(stop-u)[:,None]
    fresh,v,w,expired=freshness(raw,age,received,scale,rule)
    missing=source<0; fresh[missing]=.5; v[missing]=1000.; expired[missing]=False
    fields={"dqi_predicted":raw,"fresh_dqi":fresh,"dqi_age":age,"dqi_validity_slots":v,
            "dqi_source_slot":source,"dqi_input_cutoff_slot":np.where(source>=0,source-1,-1)}
    audit={"updates":updates.tolist(),"input_cutoffs":(updates-1).tolist(),"history_slots":200,
           "period":period,"scale":scale,"rule":rule,"rho_timing":"receive u-1 and hold",
           "non_dqi_hash_before":before,"model_identity":predictor.identity,
           "cache_array_hash":array_hash(fields),"received_cci_hash":array_hash({"cci":received}),
           "expired_fraction":float(expired.mean()),"cold_start_slots":int(missing.sum()),
           "mean_inference_ms_per_update":inference_ms,
           "research_evidence":bool(predictor.identity.get("research_evidence",False))}
    audit["signature"]=digest(audit)
    trace=replace(core,**fields,dqi_model_id="protocol_A_frozen_"+predictor.identity["target"]["target_id"],dqi_model_hash=predictor.identity["weights_hash"],
                  dqi_parameter_count=int(predictor.identity.get("parameter_count",0)),
                  dqi_inference_latency_ms=inference_ms,
                  dqi_validation_mse=float(predictor.identity.get("val_mse",float("nan"))),
                  dqi_metadata={"protocol_A":True,"protocol_A_raw_source":SOURCE_FAMILY,
                                "cache_signature":audit["signature"],"target":predictor.identity["target"]})
    if array_hash(non_dqi_arrays(trace))!=before or array_hash(non_dqi_arrays(core))!=before:
        raise AssertionError("cache changed old non-DQI background")
    return trace,audit
