"""Predeclared predictor diagnostics, with no RL final-pool performance access."""
from __future__ import annotations
import time
import numpy as np
from .data import load_prepared,raw_features,labels
from .pool import load_predictor,load_pool,load_core,check_content
from .protocol import FEATURES,digest,file_hash,read_json,write_json


def _ranks(x):
    order=np.argsort(x,kind="stable");rank=np.empty(len(x),float);sorted_x=x[order]
    starts=np.r_[0,np.flatnonzero(np.diff(sorted_x)!=0)+1];ends=np.r_[starts[1:],len(x)]
    for a,b in zip(starts,ends):rank[order[a:b]]=(a+b-1)/2
    return rank


def prediction_metrics(predicted,truth):
    p,y=np.asarray(predicted,float),np.asarray(truth,float)
    if p.shape!=y.shape or p.ndim!=2 or not len(p) or not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError("invalid prediction metric inputs")
    error=p-y;rho=[];undefined=0
    for a,b in zip(p,y):
        ra,rb=_ranks(a),_ranks(b)
        if ra.std()==0 or rb.std()==0:undefined+=1;continue
        rho.append(float(np.corrcoef(ra,rb)[0,1]))
    truth_top=y.max(1,keepdims=True)
    ties=(y==truth_top).sum(1)>1
    return {"windows":len(p),"channel_values":p.size,"mse":float(np.mean(error**2)),
            "rmse":float(np.sqrt(np.mean(error**2))),"mae":float(np.mean(np.abs(error))),"bias":float(error.mean()),
            "mean_within_window_spearman":float(np.mean(rho)) if rho else None,
            "undefined_spearman_windows":undefined,"truth_top1_tie_windows":int(ties.sum()),
            "top1_hits_any_tied_truth_max_fraction":float(np.mean(y[np.arange(len(y)),np.argmax(p,axis=1)]==y.max(1))),
            "predicted_spatial_std_mean":float(p.std(1).mean()),"truth_spatial_std_mean":float(y.std(1).mean()),
            "predicted_temporal_std_mean":float(p.std(0).mean()),"truth_temporal_std_mean":float(y.std(0).mean()),
            "per_channel_bias":error.mean(0).tolist()}


def feature_summary(features,scaler):
    from .models import validate_scaler
    mean,std=validate_scaler(scaler);f=np.asarray(features,float);scaled=(f-mean)/std
    result={}
    for i,name in enumerate(FEATURES):
        values=f[:,i::4];z=scaled[:,i::4]
        result[name]={"mean":float(values.mean()),"std":float(values.std()),"min":float(values.min()),
            "max":float(values.max()),"scaled_abs_over_3_fraction":float((np.abs(z)>3).mean())}
    return result


def transfer_diagnostics(ctx,resume=False,device="cpu",progress=None):
    predictor=load_predictor(ctx,device);lr,prepared=load_prepared(ctx);pool=load_pool(ctx,predictor.identity)
    # All N15 validation/test trajectories and all N10 checkpoint validation
    # trajectories are predeclared. Never select or adapt using RL final cores.
    tasks=[r for r in prepared["entries"] if r["split"] in ("val","test")]
    n10=[r for r in pool[1]["entries"] if r["task"]["kind"]=="validation"]
    spec={"execution_signature":ctx["signature"],"model_identity_hash":predictor.identity["identity_hash"],
          "labels_manifest_hash":file_hash(lr/"prepared.json"),"pool_signature":pool[1]["pool_signature"],
          "N15_splits":["val","test"],"N10_kind":"validation","N10_ids":[r["task"]["id"] for r in n10],
          "stride":10,"selection":"diagnostic only; no model/protocol adaptation or performance selection"}
    sig=digest(spec);path=ctx["root"]/"diagnostics/transfer_T00.json"
    if path.exists():
        old=read_json(path);check_content(old)
        if old["signature"]!=sig:raise ValueError("diagnostic inputs changed; use an independent version")
        if not resume:raise FileExistsError("completed diagnostics exist; use --resume")
        return old
    started=time.perf_counter();rows=[];total=len(tasks)+len(n10)
    for row in tasks:
        if progress:progress.update(current=f"N15_{row['split']}:{row['seed']}",completed=len(rows),total=total)
        f=np.load(lr/row["features"],mmap_mode="r");a=np.load(lr/row["anchors"])
        z=np.load(lr/row["z"]);p=predictor.predict_windows(f,a+1)
        rows.append({"collection":"N15","split":row["split"],"seed":row["seed"],
                     "features":feature_summary(f,prepared["scaler"]),
                     "raw_target_over_reference_fraction":float((z>prepared["reference_mbps"]).mean()),
                     "metrics":prediction_metrics(p,np.clip(z/prepared["reference_mbps"],0,1))})
    for row in n10:
        task=row["task"]
        if progress:progress.update(current=f"N10_{task['id']}",completed=len(rows),total=total)
        core,tail,_=load_core(ctx,task["id"],guided=False,pool=pool)
        f=raw_features(core);a=np.arange(199,core.slots,10)
        if not len(a):raise ValueError("N10 validation too short for diagnostics")
        z=labels(np.concatenate([core.quality_mbps,tail]),a,prepared["target"])
        p=predictor.predict_windows(f,a+1)
        rows.append({"collection":"N10","split":"checkpoint_validation","seed":task["seed"],"id":task["id"],
                     "features":feature_summary(f,prepared["scaler"]),
                     "raw_target_over_reference_fraction":float((z>prepared["reference_mbps"]).mean()),
                     "metrics":prediction_metrics(p,np.clip(z/prepared["reference_mbps"],0,1))})
    result={"signature":sig,"spec":spec,"rows":rows,"research_evidence":ctx["config"]["research_evidence"],
        "wall_seconds":time.perf_counter()-started,"RL_final_pool_accessed":False,"new_RL_training":0,
        "interpretation":"windows are correlated; these are descriptive trajectory metrics, not independent-sample significance or RL benefit"}
    result["content_hash"]=digest(result);write_json(path,result)
    if progress:progress.update(completed=len(rows),total=total)
    return result
