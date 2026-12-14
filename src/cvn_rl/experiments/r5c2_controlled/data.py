"""Legacy cores, independent supervision tails, and train-only DQI data."""
from __future__ import annotations

from dataclasses import dataclass,replace
import time
import numpy as np

from cvn_rl.simulation.multi_traces import (
    generate_multi_vehicle_trace, _generate_vehicle_sensing, _materialize_channel_descriptors)
from cvn_rl.simulation.traffic import generate_occupancy
from cvn_rl.simulation.dqi_labels import compute_unnormalized_dqi, fit_reference_rate
from .protocol import (FEATURES, SOURCE_FAMILY, legacy_config, array_hash, digest,
                       read_json, write_json, file_hash, validate_manifest_files)


@dataclass
class RawA:
    core: object
    rates: np.ndarray
    features: np.ndarray
    manifest: dict


def extend_quality(cfg, seed, observed, future, vehicles):
    """Reconstruct legacy latent state; future draws never reuse theta/cap RNG."""
    if cfg["channel"]["quality_family"] != "ar1" or cfg["channel"].get("ar_coefficients") is not None:
        raise ValueError("only legacy uniform-innovation AR is allowed")
    m = cfg["num_channels"]
    rng = np.random.default_rng(seed)
    occupancy = generate_occupancy(observed, m, cfg["traffic"], rng)
    _generate_vehicle_sensing(occupancy, vehicles, cfg["traffic"], rng)
    low, high = cfg["channel"]["snr_db_range"]
    bandwidth = rng.choice(np.asarray(cfg["channel"]["bandwidth_mhz"], float), size=m)
    snr = rng.uniform(float(low), float(high), (vehicles,m))
    offset = rng.normal(0., 2., (vehicles,1))
    quality = np.empty((observed+future,vehicles,m))
    tail_rng = np.random.default_rng(np.random.SeedSequence([seed,24100]))
    for t in range(len(quality)):
        active = rng if t < observed else tail_rng
        snr = .97*snr + .03*active.uniform(float(low),float(high),snr.shape)
        fading = active.normal(0.,1.,snr.shape)
        quality[t] = np.clip(bandwidth[None,:]*np.log2(1+10**((snr+offset+fading)/10)),.1,180.)
    return bandwidth,quality


def raw_features(core):
    s = core.slots
    f = np.stack([np.quantile(core.snr_db[:s],.1,axis=1,method="linear"),
                  np.quantile(core.rss_dbm[:s],.1,axis=1,method="linear"),
                  core.bandwidth_mhz[:s],core.cci[:s]],axis=-1)
    if f.shape != (s,core.num_channels,4) or not np.isfinite(f).all():
        raise ValueError("invalid observation-period feature schema")
    return f.reshape(s,-1).astype(np.float32)


def generate_raw(seed, observed, vehicles=10, split="A", future=200):
    if observed < 1 or future != 200 or vehicles not in (10,15):
        raise ValueError("invalid AR dimensions/tail")
    cfg = legacy_config(vehicles)
    core = generate_multi_vehicle_trace(cfg,seed,observed,split)
    core = replace(core,dqi_metadata={**core.dqi_metadata,"protocol_A_raw_source":SOURCE_FAMILY})
    bandwidth,rates = extend_quality(cfg,seed,observed,future,vehicles)
    np.testing.assert_array_equal(rates[:observed],core.quality_mbps)
    b,snr,rss,cci = _materialize_channel_descriptors(rates,bandwidth,cfg)
    for actual,expected in ((b,core.bandwidth_mhz),(snr,core.snr_db),(rss,core.rss_dbm),(cci,core.cci)):
        np.testing.assert_array_equal(actual[:observed],expected)
    arrays = {k:v for k,v in vars(core).items() if isinstance(v,np.ndarray)}
    manifest = {"source_family":SOURCE_FAMILY,"seed":seed,"split":split,"observed_slots":observed,
                "future_slots":future,"vehicles":vehicles,"channels":10,"future_rng_domain":24100,
                "raw_config_hash":digest(cfg),"core_array_hash":array_hash(arrays),
                "core_array_schema":{k:{"dtype":str(v.dtype),"shape":list(v.shape),
                                         "hash":array_hash({k:v})} for k,v in arrays.items()},
                "theta_hash":array_hash({"theta":core.theta}),"rate_and_tail_hash":array_hash({"rates":rates}),
                "original_prefix_preserved":True}
    return RawA(core,rates,raw_features(core),manifest)


def labels(rates, anchors, target):
    a = np.asarray(anchors,dtype=int)
    if a.ndim!=1 or np.any(a<199) or target["horizon_samples"]>200:
        raise ValueError("invalid supervised anchors/target")
    kwargs={k:v for k,v in target.items() if k!="target_id"}
    z,actual = compute_unnormalized_dqi(rates,source_indices=a,**kwargs)
    if not np.array_equal(actual,a) or not np.isfinite(z).all():
        raise ValueError("label window failure")
    return z


def fit_preprocessing(feature_sets, train_labels):
    count=0; sums=np.zeros(40); sums2=np.zeros(40)
    for f in feature_sets:
        x=np.asarray(f,dtype=float)
        if x.ndim!=2 or x.shape[1]!=40 or not np.isfinite(x).all():
            raise ValueError("invalid training features")
        count+=len(x); sums+=x.sum(0); sums2+=(x*x).sum(0)
    if not count:
        raise ValueError("no training data")
    mean=sums/count; std=np.sqrt(np.maximum(sums2/count-mean*mean,1e-8))
    scaler={"features":FEATURES,"flatten_order":"channel_then_feature","mean":mean.tolist(),
            "std":std.tolist(),"train_rows":count,"input_quantile":.1}
    scaler["hash"]=digest(scaler)
    return scaler,fit_reference_rate(train_labels,quantile=.95)


def prepare_labels(ctx, resume=False,progress=None):
    cfg=ctx["config"]; root=ctx["root"]/"data/labels"; marker=root/"prepared.json"
    if marker.exists():
        old=read_json(marker)
        if old["signature"]!=ctx["predictor_signature"]:
            raise ValueError("prepared data identity differs; use an independent version")
        _validate_prepared_metadata(ctx,root,old)
        validate_manifest_files(root,old["files"])
        if not resume: raise FileExistsError("complete data exists; use --resume")
        return old
    task=root/"preparation_task.json"
    if root.exists() and any(root.iterdir()):
        if not task.is_file() or read_json(task)["signature"]!=ctx["predictor_signature"]:
            raise ValueError("incomplete data have unverified or different inputs")
    root.mkdir(parents=True,exist_ok=True)
    write_json(task,{"signature":ctx["predictor_signature"],"status":"running","restart_semantics":"regenerate incomplete label task"})
    started=time.perf_counter(); entries=[]; sums=np.zeros(40); sums2=np.zeros(40); count=0; training_z=[]
    anchors=np.arange(199,cfg["label_slots"],cfg["stride"])
    for split,seeds in cfg["split_seeds"].items():
        for seed in seeds:
            if progress:progress.update(current=f"{split}:{seed}",completed=len(entries),total=sum(map(len,cfg["split_seeds"].values())))
            print(f"prepare-labels {split} seed={seed}",flush=True)
            b=generate_raw(seed,cfg["label_slots"],15,f"A_labels_{split}")
            z=labels(b.rates,anchors,ctx["targets"]["T00"])
            folder=root/split; folder.mkdir(exist_ok=True)
            feature=folder/f"{seed}_features.npy"; target=folder/f"{seed}_z.npy"; index=folder/f"{seed}_anchors.npy"
            np.save(feature,b.features); np.save(target,z.astype(np.float64)); np.save(index,anchors)
            raw=folder/f"{seed}_raw_source.json"; write_json(raw,b.manifest)
            entries.append({"split":split,"seed":seed,"features":str(feature.relative_to(root)),
                            "z":str(target.relative_to(root)),"anchors":str(index.relative_to(root)),
                            "raw_manifest":str(raw.relative_to(root)),"samples":len(anchors)})
            if split=="train":
                x=b.features.astype(float); count+=len(x); sums+=x.sum(0); sums2+=(x*x).sum(0); training_z.append(z)
            del b
    mean=sums/count; std=np.sqrt(np.maximum(sums2/count-mean*mean,1e-8))
    scaler={"features":FEATURES,"flatten_order":"channel_then_feature","mean":mean.tolist(),
            "std":std.tolist(),"train_rows":count,"input_quantile":.1}; scaler["hash"]=digest(scaler)
    reference=fit_reference_rate(training_z,quantile=.95)
    write_json(root/"scaler.json",scaler)
    write_json(task,{"signature":ctx["predictor_signature"],"status":"completed","restart_semantics":"regenerate incomplete label task"})
    files={p.relative_to(root).as_posix():file_hash(p) for p in root.rglob("*") if p.is_file() and p.name!="prepared.json"}
    payload={"signature":ctx["predictor_signature"],"identity_kind":"predictor_dependency_identity_v1",
             "execution_signature_at_creation":ctx["signature"],"source_family":SOURCE_FAMILY,"research_evidence":cfg["research_evidence"],
             "target":ctx["targets"]["T00"],"reference_mbps":reference,"scaler":scaler,"entries":entries,
             "files":files,"history_slots":200,"label_vehicles":15,"future_slots":200,
             "scope":"predictor-label preparation only; RL cores/checkpoint lifecycle not prepared",
             "wall_seconds":time.perf_counter()-started}
    payload["content_hash"]=digest(payload)
    write_json(marker,payload)
    if progress:progress.update(completed=len(entries),total=len(entries))
    return payload


def _validate_prepared_metadata(ctx,root,p):
    if p.get("content_hash")!=digest({k:v for k,v in p.items() if k!="content_hash"}):
        raise ValueError("prepared manifest content changed")
    if p["target"]!=ctx["targets"]["T00"] or p["scaler"]!=read_json(root/"scaler.json"):
        raise ValueError("prepared target/scaler mismatch")
    if not np.isfinite(p["reference_mbps"]) or p["reference_mbps"]<=0:
        raise ValueError("invalid prepared reference")


def load_prepared(ctx):
    root=ctx["root"]/"data/labels"; p=read_json(root/"prepared.json")
    if p["signature"]!=ctx["predictor_signature"] or p["source_family"]!=SOURCE_FAMILY:
        raise ValueError("prepared identity/source mismatch")
    _validate_prepared_metadata(ctx,root,p)
    validate_manifest_files(root,p["files"])
    return root,p
