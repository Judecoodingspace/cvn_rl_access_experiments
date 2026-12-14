"""Predetermined capacity-crossing pilot and independent scientific freeze."""
from __future__ import annotations
import copy
import math
import platform
import time
from pathlib import Path
import numpy as np
from ..protocol import ROOT,file_hash,read_json
from ..pool import load_core
from .protocol import resolve_rl,CONFIG,signed_write,signed_read,verify_inputs
from .engine import train_task,load_checkpoint,evaluate_policy

PILOT={"policy_seeds":[1],"train_slots":12000,"checkpoint_every":6000,
       "validation_episodes":10,"validation_slots":1000,"profile_slots":1000,
       "capacity_crossing_step":10000,"selection":"all four backbone/group combinations, seed1; no performance screening"}


def runtime_identity(device,threads):
    import torch
    dev=torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device=="auto" else device)
    if dev.type=="cuda":
        if not torch.cuda.is_available():raise ValueError("CUDA requested but unavailable")
        index=dev.index if dev.index is not None else torch.cuda.current_device()
        props=torch.cuda.get_device_properties(index)
        accelerator={"index":index,"name":props.name,"capability":list(torch.cuda.get_device_capability(index)),
                     "total_memory":props.total_memory}
        name=f"cuda:{index}"
    else:accelerator=None;name="cpu"
    return {"python":platform.python_version(),"torch":torch.__version__,"numpy":np.__version__,
        "cuda_build":torch.version.cuda,"device":name,"accelerator":accelerator,"torch_threads":threads,
        "cudnn_benchmark":torch.backends.cudnn.benchmark,"cudnn_deterministic":torch.backends.cudnn.deterministic,
        "deterministic_algorithms":torch.are_deterministic_algorithms_enabled()}


def forecast_policy(result,profile,cfg):
    blocks=result["learning_timing_blocks"]
    early=[b for b in blocks if b["end_step"]<=10000]
    mature=[b for b in blocks if b["start_step"]>=10000]
    if sum(b["slots"] for b in early)!=10000 or sum(b["slots"] for b in mature)<2000:
        raise ValueError("pilot must measure 10000 fill slots and at least 2000 capacity-crossing slots")
    if any(b["learn_seconds"]<=0 for b in blocks):raise ValueError("invalid measured timings")
    warm=sum(b["learn_seconds"] for b in early)
    mature_rate=sum(b["learn_seconds"] for b in mature)/sum(b["slots"] for b in mature)
    learning=warm+(cfg["train_slots"]-10000)*mature_rate
    n=cfg["train_slots"]//cfg["checkpoint_every"]
    checkpoint_validation=(result["checkpoint_evaluation_wall_seconds"]/len(result["checkpoints"]))*n
    checkpoint_io=(result["checkpoint_io_seconds"]/len(result["checkpoints"]))*n
    log_io=(result["log_io_seconds"]/len(result["checkpoints"]))*n
    evaluation=profile["evaluation_seconds"]*(cfg["final_slots"]/profile["slots"])*cfg["final_episodes"]
    record_io=profile["record_io_seconds"]*(cfg["final_slots"]/profile["slots"])*cfg["final_episodes"]
    data_io=profile["core_load_seconds"]*cfg["final_episodes"]+result["data_loading_seconds"]
    initialization=result["initialization_seconds"]
    return {"learning_seconds":learning,"checkpoint_validation_seconds":checkpoint_validation,
        "checkpoint_save_seconds":checkpoint_io,"checkpoint_log_seconds":log_io,
        "final_evaluation_seconds":evaluation,"final_record_io_seconds":record_io,"input_io_seconds":data_io,
        "initialization_seconds":initialization,"total_seconds":learning+checkpoint_validation+checkpoint_io+log_io+
            evaluation+record_io+data_io+initialization,
        "replay_fill_seconds_measured":warm,"mature_seconds_per_learning_slot":mature_rate,
        "estimated_final_slot_bytes":profile["record_bytes"]*(cfg["final_slots"]/profile["slots"])*cfg["final_episodes"],
        "estimated_checkpoint_bytes":profile["checkpoint_bytes_mean"]*n}


def summarize_forecast(rows,cfg):
    if {(r["task"]["backbone"],r["task"]["group"]) for r in rows}!={
        (b,g) for b in cfg["backbones"] for g in cfg["groups"]}:raise ValueError("all four pilot combinations required")
    components=("learning_seconds","checkpoint_validation_seconds","checkpoint_save_seconds","checkpoint_log_seconds",
                "final_evaluation_seconds","final_record_io_seconds","input_io_seconds","initialization_seconds")
    per_combination=[];sums={k:0. for k in components};total=0.;disk=0.
    count=len(cfg["policy_seeds"])
    for row in rows:
        f=row["forecast_per_policy"];per_combination.append({"backbone":row["task"]["backbone"],"group":row["task"]["group"],
            "policy_count":count,**f})
        for k in components:sums[k]+=count*f[k]
        total+=count*f["total_seconds"]
        disk+=count*(f["estimated_final_slot_bytes"]+f["estimated_checkpoint_bytes"])
    return {"per_backbone_group":per_combination,"component_seconds":sums,"total_seconds":total,"total_hours":total/3600,
        "heuristic_runtime_range_hours":[total*.75/3600,total*1.5/3600],"estimated_new_policy_slot_bytes":disk,
        "formal_policy_count":20,"checkpoint_validation_episodes":6000,"final_episodes":100,
        "learning_slots":600000,"checkpoint_validation_slots":6000000,"final_scored_slots":500000,
        "range_interpretation":"planning allowance, not a confidence interval; seed1 only, warm filesystem, linear final-record extrapolation"}


def validate_pilot_result(ctx,p):
    if not p.get("passed") or p.get("design")!=PILOT or p.get("formal_final_evaluation_performed"):
        raise ValueError("pilot failed or used a changed/performance-selected design")
    if p["runtime"]["torch_threads"]!=ctx["config"]["torch_threads"] or len(p["rows"])!=4:raise ValueError("pilot runtime/task coverage differs")
    for row in p["rows"]:
        r=row["result"]
        if r["research_evidence"] or r["train_slots"]!=12000 or r["last_training_step_terminal"]:
            raise ValueError("pilot must be a nonterminal non-scientific 12000-slot prefix")
        capacity=r["final_replay"]["capacity"]
        if not capacity-1000<=r["final_replay"]["length"]<=capacity or not r["gradient_updates"]:
            raise ValueError("pilot did not reach replay capacity")
        if row["task"]["backbone"]=="lstm_ddqn" and not r["final_replay"]["candidate_count"]:
            raise ValueError("LSTM pilot has no sequence windows")
        if r["initial_network_hash"]==r["final_network_hash"] or r["checkpoint_validation_episodes"]!=20:
            raise ValueError("pilot did not perform real learning/validation")
        if not r["training"]["packet_bits_conserved"] or not row["checkpoint_roundtrip_verified"]:
            raise ValueError("pilot integrity checks incomplete")
        for k,v in row["forecast_per_policy"].items():
            if isinstance(v,(int,float)) and (not math.isfinite(v) or v<0):raise ValueError("invalid forecast")
    recomputed=summarize_forecast(p["rows"],ctx["config"])
    if recomputed!=p["forecast"]:raise ValueError("pilot forecast differs from actual timings")


def run_pilot(ctx,config_path=CONFIG,resume=False,device="cuda",progress=None):
    path=ctx["root"]/"pilot.json";runtime=runtime_identity(device,ctx["config"]["torch_threads"])
    if path.exists():
        old=signed_read(path,ctx["signature"]);validate_pilot_result(ctx,old)
        if old["runtime"]!=runtime:raise ValueError("pilot measured a different runtime")
        for rel,h in old["pilot_files"].items():
            if file_hash(ctx["root"]/rel)!=h:raise ValueError("pilot artifact changed")
        if not resume:raise FileExistsError("completed pilot exists; use --resume")
        return old
    signed_read(ctx["root"]/"lifecycle_validation.json",ctx["signature"])
    signed_read(ctx["root"]/"task_manifest.json",ctx["signature"])
    verify_inputs(ctx)
    child_root=ctx["root"]/"pilot_runs"/ctx["signature"][:16]
    child=resolve_rl(config_path,{"research_evidence":False,"output_root":str(child_root),
        **{k:v for k,v in PILOT.items() if k in ("policy_seeds","train_slots","checkpoint_every","validation_episodes","validation_slots")}})
    started=time.perf_counter();rows=[];profile_dir=child_root/"profiles";profile_dir.mkdir(parents=True,exist_ok=True)
    for index,task in enumerate(child["tasks"]):
        if progress:progress.update(current=task["id"],completed=index,total=4,phase="pilot replay fill and mature learning")
        result=train_task(child,task,resume=resume,device=runtime["device"],progress=progress)
        cp=result["checkpoints"][-1];agent=load_checkpoint(child,task,cp,runtime["device"])
        loaded=time.perf_counter();trace,_,_=load_core(child["base"],task["validation_cores"][0],pool=child["pool"])
        core_load=time.perf_counter()-loaded
        evaluation,arrays=evaluate_policy(agent,[trace],task["group"],PILOT["profile_slots"],keep_slots=True)
        written=time.perf_counter();target=profile_dir/(task["id"]+"_validation_slots.npz")
        partial=target.with_suffix(".partial.npz");np.savez_compressed(partial,**arrays[0]);partial.replace(target)
        record_io=time.perf_counter()-written
        profile={"slots":PILOT["profile_slots"],"evaluation_seconds":evaluation["wall_seconds"],"record_io_seconds":record_io,
            "record_bytes":target.stat().st_size,"core_load_seconds":core_load,
            "checkpoint_bytes_mean":float(np.mean([(child_root/c["path"]).stat().st_size for c in result["checkpoints"]]))}
        signed_write(profile_dir/(task["id"]+".json"),{"signature":child["signature"],"profile":profile,
            "data_role":"checkpoint validation, not formal final evaluation","no_learning_verified":evaluation["no_learning_verified"],
            "slots_sha256":file_hash(target)})
        rows.append({"task":task,"result":result,"profile":profile,"checkpoint_roundtrip_verified":True,
                     "forecast_per_policy":forecast_policy(result,profile,ctx["config"])})
    pilot_files={p.relative_to(ctx["root"]).as_posix():file_hash(p) for p in child_root.rglob("*") if p.is_file()}
    result={"signature":ctx["signature"],"passed":True,"research_evidence":False,"design":PILOT,"runtime":runtime,
        "rows":rows,"forecast":summarize_forecast(rows,ctx["config"]),"pilot_files":pilot_files,
        "wall_seconds":time.perf_counter()-started,"formal_RL_policies_trained":0,"formal_final_evaluation_performed":False,
        "final_trace_arrays_loaded_for_pilot":False,
        "interpretation":"pilot gates implementation, memory isolation, finite parameters and cost; not Full-P performance or convergence"}
    validate_pilot_result(ctx,result)
    if progress:progress.update(completed=4,total=4,phase="pilot complete")
    return signed_write(path,result)


def runtime_preflight(ctx,device="cuda",resume=False):
    path=ctx["root"]/"RL_preflight.json"
    p=signed_read(ctx["root"]/"pilot.json",ctx["signature"]);validate_pilot_result(ctx,p)
    if p["runtime"]!=runtime_identity(device,ctx["config"]["torch_threads"]):raise ValueError("runtime changed after pilot")
    for rel,h in p["pilot_files"].items():
        if file_hash(ctx["root"]/rel)!=h:raise ValueError("pilot artifact changed")
    manifest=signed_read(ctx["root"]/"task_manifest.json",ctx["signature"])
    validation=signed_read(ctx["root"]/"lifecycle_validation.json",ctx["signature"])
    if not validation["passed"] or manifest["tasks"]!=ctx["tasks"]:raise ValueError("task/test gate mismatch")
    if path.exists():
        previous=signed_read(path,ctx["signature"])
        if not resume:raise FileExistsError("preflight exists; use --resume")
        if previous["pilot_sha256"]!=file_hash(ctx["root"]/"pilot.json"):raise ValueError("preflight pilot changed")
        verify_inputs(ctx);return previous
    return signed_write(path,{"signature":ctx["signature"],"passed":True,"input_verification":verify_inputs(ctx),
        "pilot_sha256":file_hash(ctx["root"]/"pilot.json"),"runtime":p["runtime"],
        "policies":20,"final_episodes":100,"checkpoint_validation_episodes":6000,
        "formal_RL_started":False,"gates_do_not_establish_DQI_gain":True})


def freeze_science(ctx,device="cuda",resume=False):
    path=ctx["root"]/"science_frozen.json"
    if (ctx["root"]/"training").exists():raise ValueError("freeze must precede all formal policy training")
    pre=signed_read(ctx["root"]/"RL_preflight.json",ctx["signature"])
    pilot=signed_read(ctx["root"]/"pilot.json",ctx["signature"]);validate_pilot_result(ctx,pilot)
    if not pre["passed"] or pre["pilot_sha256"]!=file_hash(ctx["root"]/"pilot.json"):raise ValueError("preflight is not current")
    if pilot["runtime"]!=runtime_identity(device,ctx["config"]["torch_threads"]):raise ValueError("runtime changed")
    for rel,h in pilot["pilot_files"].items():
        if file_hash(ctx["root"]/rel)!=h:raise ValueError("pilot artifact changed")
    gates={name:file_hash(ctx["root"]/name) for name in ("task_manifest.json","lifecycle_validation.json","RL_preflight.json","pilot.json")}
    for name in gates:signed_read(ctx["root"]/name,ctx["signature"])
    verify_inputs(ctx)
    if path.exists():
        old=signed_read(path,ctx["signature"])
        if not resume:raise FileExistsError("science freeze exists; use --resume")
        if old["gate_files"]!=gates:raise ValueError("existing freeze gates changed")
        return old
    return signed_write(path,{"signature":ctx["signature"],"kind":"protocol_A_dual_nominal_science_freeze_v1",
        "tasks":ctx["tasks"],"recipes":ctx["recipes"],"input_artifacts":ctx["input_artifacts"],"sources":ctx["sources"],
        "gate_files":gates,"runtime":pilot["runtime"],"forecast":pilot["forecast"],"pilot_files":pilot["pilot_files"],
        "scope":"20 nominal policies only, not the full sensitivity matrix","formal_RL_started":False,
        "policy_count":20,"final_episodes":100,"checkpoint_validation_episodes":6000})
