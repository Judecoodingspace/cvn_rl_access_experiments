"""Nominal input gate: old-prefix, causal guidance, neutral P, and packet books."""
from __future__ import annotations
import time
import numpy as np
from .pool import load_predictor,load_pool,load_core,check_content
from .protocol import legacy_config,array_hash,digest,read_json,write_json,file_hash
from .guidance import non_dqi_arrays
from .environment import ProtocolAEnv
from cvn_rl.simulation.multi_traces import generate_multi_vehicle_trace
from cvn_rl.simulation.state_builder import feature_slices


def replay_invariance(trace,slots=240):
    f,p=ProtocolAEnv(trace,"F"),ProtocolAEnv(trace,"P")
    x,_=f.reset();y,_=p.reset();fields=feature_slices(10,f.state_features)
    keep=np.ones(66,bool)
    for k in ("fresh_dqi","dqi_age","dqi_available"):keep[fields[k]]=False
    served=np.zeros(10);count=min(slots,trace.slots)
    for t in range(count):
        np.testing.assert_array_equal(x[:,keep],y[:,keep])
        np.testing.assert_array_equal(y[:,fields["fresh_dqi"]],np.full((10,10),.5))
        np.testing.assert_array_equal(y[:,fields["dqi_age"]],np.zeros((10,10)))
        np.testing.assert_array_equal(y[:,fields["dqi_available"]],np.zeros((10,1)))
        masks=[np.stack([i["action_mask"] for i in e.agent_infos()]) for e in (f,p)]
        np.testing.assert_array_equal(*masks)
        actions=np.array([valid[(t+v)%len(valid)] for v in range(10) for valid in [np.flatnonzero(masks[0][v])]])
        x,r,_,a=f.step(actions);y,s,_,b=p.step(actions)
        np.testing.assert_array_equal(r,s)
        for k in ("served_bits","actual_interference_mw","queue_lengths","packet_generated","packet_dropped",
                  "packet_completed","pu_violation_per_channel","transmitted","contention_lost"):
            np.testing.assert_array_equal(a[k],b[k])
        served+=a["served_bits"]
        # Includes the next slot's already queued arrivals at an intermediate stop.
        for env in (f,p):
            residual=np.array([sum(packet[0] for packet in q) for q in env.queues])
            queued=np.array([len(q) for q in env.queues])
            np.testing.assert_array_equal(env.generated_packets,env.dropped_packets+env.completed_packets+queued)
            np.testing.assert_allclose(env.generated_packets*32000,env.dropped_packets*32000+served+residual,rtol=0,atol=1e-6)
    return {"slots":count,"non_dqi_observation_columns":int(keep.sum()),"packet_count_book":True,
            "packet_bit_book":True,"same_actions_mask_reward_physics":True}


def nominal_preflight(ctx,resume=False,device="cpu",progress=None):
    predictor=load_predictor(ctx,device);pool=load_pool(ctx,predictor.identity,verify_all=True)
    validation=read_json(ctx["root"]/"interface_validation.json")
    if not validation.get("passed") or validation.get("execution_signature")!=ctx["signature"]:
        raise ValueError("run validate for the current execution sources first")
    diag_path=ctx["root"]/"diagnostics/transfer_T00.json";diag=read_json(diag_path);check_content(diag)
    if diag["spec"]["execution_signature"]!=ctx["signature"] or diag["spec"]["pool_signature"]!=pool[1]["pool_signature"]:
        raise ValueError("run current transfer diagnostics first")
    spec={"execution_signature":ctx["signature"],"pool_signature":pool[1]["pool_signature"],
          "diagnostics_hash":file_hash(diag_path),"validation_hash":file_hash(ctx["root"]/"interface_validation.json"),
          "research_evidence":ctx["config"]["research_evidence"]}
    path=ctx["root"]/"nominal_input_preflight.json";sig=digest(spec)
    if path.exists():
        old=read_json(path);check_content(old)
        if old["signature"]!=sig:raise ValueError("preflight inputs changed; use an independent version")
        if not resume:raise FileExistsError("completed input preflight exists; use --resume")
        return old
    started=time.perf_counter();checks=[];prefix=[];seen=set()
    for row in pool[1]["entries"]:
        task=row["task"]
        if progress:progress.update(current=task["id"],completed=len(checks),total=len(pool[1]["entries"]))
        trace,audit,_=load_core(ctx,task["id"],pool=pool)
        source=trace.dqi_source_slot;cutoff=trace.dqi_input_cutoff_slot
        assert np.all((source<0)|(source<=np.arange(trace.slots)))
        np.testing.assert_array_equal(cutoff,np.where(source>=0,source-1,-1))
        assert audit["period"]==10 and audit["rule"]=="exp" and audit["scale"]==1.
        for group in ("F","P"):
            obs,_=ProtocolAEnv(trace,group).reset()
            assert obs.shape==(10,66) and np.isfinite(obs).all()
        checks.append({"id":task["id"],"slots":trace.slots,"verified":True})
        if task["kind"] not in seen:
            seen.add(task["kind"])
            raw,tail,_=load_core(ctx,task["id"],guided=False,pool=pool)
            original=generate_multi_vehicle_trace(legacy_config(),task["seed"],task["slots"],f"A_{task['kind']}")
            arrays=0
            for k,v in vars(original).items():
                if isinstance(v,np.ndarray):np.testing.assert_array_equal(v,getattr(raw,k));arrays+=1
            assert tail.shape==(200,10,10) and raw.quality_lookahead_mbps.shape==(0,10,10)
            assert array_hash(non_dqi_arrays(trace))==array_hash(non_dqi_arrays(original))
            prefix.append({"id":task["id"],"slots":task["slots"],"old_arrays_exactly_equal":arrays,
                           "supervision_tail_separate":True,"replay":replay_invariance(trace)})
    result={"signature":sig,"spec":spec,"pool_cores_checked":checks,"representative_prefix_checks":prefix,
            "passed":True,"new_RL_training":0,"wall_seconds":time.perf_counter()-started,
            "scope":"input integrity only; DDQN/checkpoint lifecycle, pilot budget and scientific freeze still required",
            "scientific_freeze":False,"DQI_benefit_verified":False}
    result["content_hash"]=digest(result);write_json(path,result)
    if progress:progress.update(completed=len(checks),total=len(checks))
    return result
