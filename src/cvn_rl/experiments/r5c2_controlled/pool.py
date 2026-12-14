"""Persist the nominal N10 cores and shared F/P guidance; no RL learning."""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import time
import numpy as np
from cvn_rl.simulation.multi_traces import MultiVehicleAccessTrace
from .protocol import SOURCE_FAMILY,ROOT,digest,array_hash,file_hash,read_json,write_json,validate_manifest_files
from .data import generate_raw,load_prepared
from .guidance import cache_dqi,DQI_FIELDS,non_dqi_arrays


def load_predictor(ctx,device="cpu"):
    from .models import FrozenDQI
    root,p=load_prepared(ctx)
    return FrozenDQI(ctx["root"]/"models/T00",ctx["targets"]["T00"],p["scaler"]["hash"],
        ctx["predictor_signature"],file_hash(root/"prepared.json"),allow_smoke=not ctx["config"]["research_evidence"],
        device=device,expected_reference_mbps=p["reference_mbps"])


def pool_identity(ctx,model):
    names={"protocol.py","data.py","guidance.py","environment.py","models.py","pool.py",
           "multi_traces.py","multi_env.py","traffic.py","dqi_labels.py","rate_model.py",
           "state_builder.py","actions.py","attention_lstm.py","config.frozen.json","final_checkpoint_results.csv"}
    return {"version":"protocol_A_nominal_pool_v1","source_family":SOURCE_FAMILY,
            "research_evidence":ctx["config"]["research_evidence"],"predictor_identity_hash":model["identity_hash"],
            "background":ctx["background"],"budget":ctx["config"]["rl_budget"],"tasks":ctx["pool_tasks"],
            "condition":{"id":"C00","target":"T00","period":10,"scale":1.,"rule":"exp"},
            "sources":{p:h for p,h in ctx["sources"].items() if Path(p).name in names}}


def _seal(value):
    return {**value,"content_hash":digest(value)}


def check_content(value):
    if value.get("content_hash")!=digest({k:v for k,v in value.items() if k!="content_hash"}):
        raise ValueError("manifest content changed")


def _save_arrays(path,arrays):
    partial=path.with_name(path.stem+".partial.npz")
    np.savez_compressed(partial,**arrays);partial.replace(path)


def _scalars(core):
    result={}
    for k,v in vars(core).items():
        if isinstance(v,np.ndarray):continue
        result[k]={"nonfinite":"nan"} if isinstance(v,float) and np.isnan(v) else v
    return result


def _core(folder):
    meta=read_json(folder/"scalars.json")
    for k,v in list(meta.items()):
        if v=={"nonfinite":"nan"}:meta[k]=float("nan")
    with np.load(folder/"raw_core.npz",allow_pickle=False) as z:
        arrays={k:z[k] for k in z.files}
    return MultiVehicleAccessTrace(**arrays,**meta)


def _check_entry(folder,row,pool_sig):
    check_content(row)
    if row["pool_signature"]!=pool_sig:raise ValueError("different pool inputs")
    validate_manifest_files(folder,row["files"])


def prepare_pool(ctx,resume=False,device="cpu",progress=None):
    predictor=load_predictor(ctx,device);identity=pool_identity(ctx,predictor.identity);sig=digest(identity)
    root=ctx["root"]/"data/rl_pool";marker=root/"prepared.json";task=root/"preparation_task.json"
    if marker.exists():
        p=read_json(marker);check_content(p)
        if p["pool_signature"]!=sig:raise ValueError("completed pool identity differs; choose an independent version")
        if not resume:raise FileExistsError("completed pool exists; use --resume")
        load_pool(ctx,predictor.identity,verify_all=True)
        return p
    if root.exists() and any(root.iterdir()):
        if not task.is_file() or read_json(task).get("pool_signature")!=sig:
            raise ValueError("incomplete pool uses unverified/different inputs")
    root.mkdir(parents=True,exist_ok=True)
    write_json(task,{"pool_signature":sig,"status":"running","restart_semantics":"verify completed cores; regenerate incomplete core"})
    started=time.perf_counter();entries=[]
    for spec in ctx["pool_tasks"]:
        if progress:progress.update(current=spec["id"],completed=len(entries),total=len(ctx["pool_tasks"]))
        folder=root/spec["id"];done=folder/"completed.json"
        if done.exists():
            if not resume:raise FileExistsError("partial pool contains completed cores; use --resume")
            row=read_json(done);_check_entry(folder,row,sig)
            if row["task"]!=spec:raise ValueError("core task changed")
            entries.append(row);continue
        folder.mkdir(parents=True,exist_ok=True)
        print(f"prepare-rl-data {spec['id']} seed={spec['seed']} slots={spec['slots']}",flush=True)
        b=generate_raw(spec["seed"],spec["slots"],10,f"A_{spec['kind']}")
        trace,audit=cache_dqi(b.core,predictor)
        _save_arrays(folder/"raw_core.npz",{k:v for k,v in vars(b.core).items() if isinstance(v,np.ndarray)})
        write_json(folder/"scalars.json",_scalars(b.core))
        # Tail is stored separately and is never attached to an environment trace.
        temp=folder/"quality_tail.partial.npy";np.save(temp,b.rates[b.core.slots:]);temp.replace(folder/"quality_tail.npy")
        _save_arrays(folder/"guidance.npz",{k:getattr(trace,k) for k in DQI_FIELDS})
        write_json(folder/"guidance.json",{"audit":audit,"trace_scalars":_scalars(trace)})
        write_json(folder/"raw_source.json",b.manifest)
        files={p.name:file_hash(p) for p in folder.iterdir() if p.is_file() and p.name!="completed.json" and ".partial." not in p.name}
        row=_seal({"pool_signature":sig,"task":spec,"files":files,"source_manifest":b.manifest,
                   "non_dqi_array_hash":array_hash(non_dqi_arrays(trace)),"cache_array_hash":audit["cache_array_hash"],
                   "cache_signature":audit["signature"],"cache_audit_summary":{
                       k:audit[k] for k in ("cold_start_slots","expired_fraction","mean_inference_ms_per_update")},
                   "research_evidence":ctx["config"]["research_evidence"]})
        write_json(done,row);entries.append(row)
        del b,trace
    budget=ctx["config"]["rl_budget"];policies=2*len(budget["policy_seeds"])
    files={p.relative_to(root).as_posix():file_hash(p) for p in root.rglob("*")
           if p.is_file() and p.name!="prepared.json" and ".partial." not in p.name}
    result=_seal({"pool_signature":sig,"identity":identity,"execution_signature_at_creation":ctx["signature"],
        "entries":entries,"files":files,"research_evidence":ctx["config"]["research_evidence"],
        "source_family":SOURCE_FAMILY,"shared_by_groups":["F","P"],"warmup_slots":0,
        "unique_cores":len(entries),"expected_new_RL_policies":policies,
        "expected_checkpoint_validation_episodes":policies*(budget["train_slots"]//budget["checkpoint_every"])*budget["validation_episodes"],
        "expected_final_episodes":policies*budget["final_episodes"],"wall_seconds":time.perf_counter()-started,
        "scope":"nominal C00/P input pool; no policies trained or scientific freeze"})
    write_json(marker,result)
    write_json(task,{"pool_signature":sig,"status":"completed","restart_semantics":"verify completed pool; no overwrite"})
    # The task state is part of the sealed file list; update it before the final seal.
    result["files"]["preparation_task.json"]=file_hash(task)
    result.pop("content_hash");result=_seal(result);write_json(marker,result)
    if progress:progress.update(completed=len(entries),total=len(entries))
    return result


def load_pool(ctx,model_identity=None,verify_all=False):
    root=ctx["root"]/"data/rl_pool";p=read_json(root/"prepared.json");check_content(p)
    if model_identity is None:model_identity=read_json(ctx["root"]/"models/T00/model_meta.json")
    expected=pool_identity(ctx,model_identity)
    if p["identity"]!=expected or p["pool_signature"]!=digest(expected):raise ValueError("pool identity mismatch")
    if [row["task"] for row in p["entries"]]!=ctx["pool_tasks"]:raise ValueError("incomplete/reordered pool tasks")
    if verify_all:validate_manifest_files(root,p["files"])
    return root,p


def load_core(ctx,task_id,guided=True,pool=None):
    root,p=pool if pool is not None else load_pool(ctx)
    matches=[r for r in p["entries"] if r["task"]["id"]==task_id]
    if len(matches)!=1:raise ValueError("unknown core task")
    row=matches[0];folder=root/task_id;_check_entry(folder,row,p["pool_signature"])
    core=_core(folder)
    if array_hash({k:v for k,v in vars(core).items() if isinstance(v,np.ndarray)})!=row["source_manifest"]["core_array_hash"]:
        raise ValueError("raw core array identity changed")
    if not guided:return core,np.load(folder/"quality_tail.npy",allow_pickle=False),row
    record=read_json(folder/"guidance.json");audit=record["audit"]
    if audit["signature"]!=digest({k:v for k,v in audit.items() if k!="signature"}):raise ValueError("guidance audit changed")
    if audit["model_identity"]["identity_hash"]!=p["identity"]["predictor_identity_hash"]:
        raise ValueError("cache uses another predictor")
    with np.load(folder/"guidance.npz",allow_pickle=False) as z:fields={k:z[k] for k in z.files}
    if set(fields)!=DQI_FIELDS or array_hash(fields)!=row["cache_array_hash"]:raise ValueError("guidance arrays changed")
    scalars=record["trace_scalars"]
    # Only DQI scalar metadata is replaced; legacy theta model metadata is retained.
    names=("dqi_model_id","dqi_model_hash","dqi_parameter_count","dqi_inference_latency_ms","dqi_validation_mse","dqi_metadata")
    trace=replace(core,**fields,**{k:scalars[k] for k in names})
    if array_hash(non_dqi_arrays(trace))!=row["non_dqi_array_hash"] or trace.quality_lookahead_mbps.size:
        raise ValueError("cache changed background or exposed future")
    return trace,audit,row
