"""Legacy ESN/LSTM learning, isolated evaluation, and strict policy checkpoints."""
from __future__ import annotations
import copy
from dataclasses import asdict
import hashlib
import random
import time
import numpy as np
from ..environment import ProtocolAEnv
from ..protocol import STATE_A,file_hash,write_json
from ..pool import load_core
from .protocol import RECIPES,signed_read,signed_write
from .metrics import EpisodeMetrics


def tree_hash(value):
    """Hash tensors/arrays/optimizer dictionaries without consuming RNG."""
    import torch
    h=hashlib.sha256()
    def visit(v):
        if torch.is_tensor(v):v=v.detach().cpu().numpy()
        if isinstance(v,np.ndarray):
            a=np.ascontiguousarray(v);h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
        elif isinstance(v,dict):
            for k in sorted(v,key=repr):h.update(repr(k).encode());visit(v[k])
        elif isinstance(v,(list,tuple)):
            h.update(type(v).__name__.encode());h.update(str(len(v)).encode())
            for x in v:visit(x)
        else:h.update(repr(v).encode())
    visit(value);return h.hexdigest()


def network_hash(agent):
    return tree_hash({"q":agent.q_net.state_dict(),"target":agent.target_net.state_dict(),
                      "win":getattr(agent,"win",None),"wres":getattr(agent,"wres",None)})


def capture_rng():
    import torch
    return {"python":random.getstate(),"numpy":np.random.get_state(),"torch":torch.get_rng_state().clone(),
            "cuda":torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    import torch
    random.setstate(state["python"]);np.random.set_state(state["numpy"]);torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:torch.cuda.set_rng_state_all(state["cuda"])


def replay_structure(agent):
    r=agent.replay
    if hasattr(r,"streams"):
        return {"length":len(r),"stream_lengths":{str(k):len(v) for k,v in r.streams.items()},
                "candidate_count":r.num_windows,"capacity":r.capacity,"window_length":r.window_length}
    return {"length":len(r),"capacity":r.capacity}


def learning_seal(agent):
    return {"networks":network_hash(agent),"optimizer":tree_hash(agent.optimizer.state_dict()),
            "env_steps":agent.env_steps,"gradient_updates":getattr(agent,"gradient_updates",0),
            "last_q_loss":repr(getattr(agent,"last_q_loss",None)),"replay":replay_structure(agent)}


def new_agent(backbone,seed,device="cpu",threads=4):
    import torch
    from cvn_rl.agents.shared_multi import SharedDQNAgent,SharedLSTMDDQNAgent
    if backbone not in RECIPES:raise ValueError("unsupported backbone")
    torch.set_num_threads(threads)
    dev=torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device=="auto" else device)
    if dev.type=="cuda" and not torch.cuda.is_available():raise ValueError("CUDA requested but unavailable")
    if backbone=="proposed_esn_ddqn":
        class TrackedESN(SharedDQNAgent):
            def _update_network(self):
                super()._update_network();self.gradient_updates+=1
        agent=TrackedESN(backbone,10,10,seed,double_q=True,esn=True,**RECIPES[backbone]);agent.gradient_updates=0
    else:agent=SharedLSTMDDQNAgent(backbone,10,10,seed,**RECIPES[backbone])
    agent.device=dev
    return agent


def initialized_agent(backbone,seed,observations,device="cpu",threads=4):
    agent=new_agent(backbone,seed,device,threads);agent._ensure_initialized(observations);agent.reset_episode()
    if agent.input_dim!=66:raise ValueError("policy input is not 66 dimensional")
    return agent


def assert_finite(agent):
    import torch
    for module in (agent.q_net,agent.target_net):
        if any(not torch.isfinite(p).all().item() for p in module.parameters()):raise ValueError("nonfinite policy weights")
        if any(p.grad is not None and not torch.isfinite(p.grad).all().item() for p in module.parameters()):
            raise ValueError("nonfinite policy gradient")
    for state in agent.optimizer.state.values():
        if any(torch.is_tensor(v) and not torch.isfinite(v).all().item() for v in state.values()):
            raise ValueError("nonfinite optimizer state")


def evaluate_policy(agent,traces,group,slots=None,keep_slots=False,progress=None):
    """Even failure restores live training memory, exploration, and global RNG.

    A live initialized agent is required: lazy initialization would alter the
    weights and Torch RNG. The training environment is never passed here.
    """
    if agent.q_net is None:raise ValueError("initialize the policy before evaluation")
    before=learning_seal(agent);runtime=agent.snapshot_runtime_state();rng=capture_rng()
    modes=(agent.q_net.training,agent.target_net.training);rows=[];arrays=[];started=time.perf_counter()
    try:
        agent.set_eval_mode(True);agent.q_net.eval();agent.target_net.eval()
        for episode,trace in enumerate(traces):
            env=ProtocolAEnv(trace,group);obs,infos=env.reset();agent.reset_episode()
            metric=EpisodeMetrics(trace,keep_slots)
            count=trace.slots if slots is None else min(int(slots),trace.slots)
            for step in range(count):
                actions=agent.select_actions(obs,infos)
                for action,info in zip(actions,infos):
                    if not info["action_mask"][action]:raise AssertionError("policy selected a masked action")
                nxt,rewards,done,record=env.step(actions);next_infos=env.agent_infos()
                # Exercise the original eval-mode no-learning branch.
                agent.observe_batch(obs,actions,rewards,nxt,done,infos,next_infos)
                metric.add(record);obs,infos=nxt,next_infos
                if progress and (step+1)%200==0:progress(episode,step+1,count)
            row=metric.finish(env);row["episode_index"]=episode;row["trace_seed"]=trace.seed
            rows.append(row)
            if keep_slots:arrays.append(metric.slot_arrays())
    finally:
        agent.restore_runtime_state(runtime);agent.q_net.train(modes[0]);agent.target_net.train(modes[1]);restore_rng(rng)
        after=learning_seal(agent)
        if before!=after:raise AssertionError("evaluation changed learning weights/optimizer/replay/step state")
        if tree_hash(asdict(agent.snapshot_runtime_state()))!=tree_hash(asdict(runtime)) or tree_hash(capture_rng())!=tree_hash(rng):
            raise AssertionError("evaluation runtime/RNG restoration failed")
    return {"episodes":rows,"wall_seconds":time.perf_counter()-started,"no_learning_verified":True,
            "runtime_and_global_rng_restored":True},arrays


def checkpoint_spec(ctx,task,step):
    return {"signature":ctx["signature"],"task":task,"learning_step":step,"input_dimension":66,
        "state_features":STATE_A,"recipe":RECIPES[task["backbone"]],"pool_signature":ctx["pool"][1]["pool_signature"],
        "DQI_model_identity_hash":ctx["model"]["identity_hash"],"DQI_weights_hash":ctx["model"]["weights_hash"],
        "DQI_scaler_hash":ctx["model"]["scaler"]["hash"],"DQI_reference_mbps":ctx["model"]["reference_mbps"],
        "research_evidence":ctx["config"]["research_evidence"]}


def save_checkpoint(ctx,task,agent,path):
    import torch
    assert_finite(agent);path.parent.mkdir(parents=True,exist_ok=True)
    spec=checkpoint_spec(ctx,task,agent.env_steps)
    payload={"spec":spec,"q":agent.q_net.state_dict(),"target":agent.target_net.state_dict(),
        "win":getattr(agent,"win",None),"wres":getattr(agent,"wres",None),
        "network_hash":network_hash(agent),"runtime":asdict(agent.snapshot_runtime_state()),
        "gradient_updates":agent.gradient_updates,"restart_semantics":"weights/memory saved; no optimizer/replay continuation"}
    temp=path.with_name(path.stem+".partial.pt");torch.save(payload,temp);temp.replace(path)
    record=signed_write(path.with_suffix(".json"),{"signature":ctx["signature"],"spec":spec,
        "checkpoint_file":path.name,"file_sha256":file_hash(path),"network_hash":payload["network_hash"],
        "gradient_updates":agent.gradient_updates})
    return {"path":str(path.relative_to(ctx["root"])),"metadata":str(path.with_suffix(".json").relative_to(ctx["root"])),
            "file_sha256":record["file_sha256"],"metadata_sha256":file_hash(path.with_suffix(".json")),"learning_step":agent.env_steps}


def load_checkpoint(ctx,task,record,device="cpu"):
    import torch
    from cvn_rl.agents.shared_multi import RuntimeSnapshot
    path=ctx["root"]/record["path"];meta=ctx["root"]/record["metadata"]
    if file_hash(path)!=record["file_sha256"] or file_hash(meta)!=record["metadata_sha256"]:raise ValueError("checkpoint file/hash changed")
    metadata=signed_read(meta,ctx["signature"]);expected=checkpoint_spec(ctx,task,record["learning_step"])
    if metadata["spec"]!=expected:raise ValueError("checkpoint task/backbone/group/schema mismatch")
    x=torch.load(path,map_location="cpu",weights_only=False)
    if x["spec"]!=expected:raise ValueError("checkpoint payload interface mismatch")
    agent=initialized_agent(task["backbone"],task["policy_seed"],np.zeros((10,66)),device,ctx["config"]["torch_threads"])
    agent.q_net.load_state_dict(x["q"]);agent.target_net.load_state_dict(x["target"])
    if task["backbone"]=="proposed_esn_ddqn":
        if not isinstance(x["win"],np.ndarray) or x["win"].shape!=(128,66) or x["wres"].shape!=(128,128):
            raise ValueError("invalid ESN fixed matrices")
        agent.win=x["win"].copy();agent.wres=x["wres"].copy()
    elif x["win"] is not None or x["wres"] is not None:raise ValueError("LSTM checkpoint contains ESN matrices")
    agent.env_steps=record["learning_step"];agent.gradient_updates=x["gradient_updates"]
    agent.restore_runtime_state(RuntimeSnapshot(**x["runtime"]))
    if network_hash(agent)!=x["network_hash"] or x["network_hash"]!=metadata["network_hash"]:
        raise ValueError("loaded policy weights differ")
    assert_finite(agent);return agent


def require_scientific_freeze(ctx,device=None):
    if not ctx["config"]["research_evidence"]:return
    path=ctx["root"]/"science_frozen.json"
    if not path.exists():raise RuntimeError("formal RL requires independent lifecycle validation, pilot and scientific freeze; not completed yet")
    frozen=signed_read(path,ctx["signature"])
    if frozen.get("tasks")!=ctx["tasks"] or frozen.get("input_artifacts")!=ctx["input_artifacts"]:
        raise ValueError("scientific freeze task/input mismatch")
    required={"task_manifest.json","lifecycle_validation.json","RL_preflight.json","pilot.json"}
    if set(frozen.get("gate_files",{}))!=required:raise ValueError("scientific freeze requires all four independent gates")
    for rel,h in frozen["gate_files"].items():
        if file_hash(ctx["root"]/rel)!=h:raise ValueError("scientific freeze gate changed")
    for name in ("lifecycle_validation.json","RL_preflight.json","pilot.json"):
        if not signed_read(ctx["root"]/name,ctx["signature"]).get("passed"):
            raise ValueError("scientific freeze contains a failing gate")
    if device is not None:
        from .pilot import runtime_identity
        current=runtime_identity(device,ctx["config"]["torch_threads"])
        if current!=frozen["runtime"]:raise ValueError("runtime/device differs from measured frozen runtime")


def train_task(ctx,task,resume=False,device="cpu",progress=None):
    require_scientific_freeze(ctx,device)
    cfg=ctx["config"];folder=ctx["root"]/"training"/task["id"];marker=folder/"completed.json";taskfile=folder/"task.json"
    if marker.exists():
        result=signed_read(marker,ctx["signature"])
        if not resume:raise FileExistsError("completed policy exists; use --resume")
        if result["task"]!=task or result["train_slots"]!=cfg["train_slots"]:raise ValueError("completed task differs")
        for name,h in result["files"].items():
            if file_hash(folder/name)!=h:raise ValueError("completed training artifact changed")
        return result
    if folder.exists() and any(folder.iterdir()):
        old=signed_read(taskfile,ctx["signature"])
        if old["task"]!=task:raise ValueError("incomplete task identity differs")
        if not resume:raise FileExistsError("incomplete task exists; --resume restarts from step0")
    folder.mkdir(parents=True,exist_ok=True)
    signed_write(taskfile,{"signature":ctx["signature"],"task":task,"status":"running","restart_semantics":"step0; no optimizer/replay continuation"})
    pipeline_start=time.perf_counter();loading_start=pipeline_start
    trace,_,_=load_core(ctx["base"],task["train_core"],pool=ctx["pool"])
    vals=[load_core(ctx["base"],name,pool=ctx["pool"])[0] for name in task["validation_cores"]]
    data_loading_seconds=time.perf_counter()-loading_start
    initialization_start=time.perf_counter();env=ProtocolAEnv(trace,task["group"]);obs,infos=env.reset()
    agent=initialized_agent(task["backbone"],task["policy_seed"],obs,device,cfg["torch_threads"])
    initial=network_hash(agent);metric=EpisodeMetrics(trace);cps=[];validation_rows=[];logs=[]
    initialization_seconds=time.perf_counter()-initialization_start
    started=time.perf_counter();learn_seconds=0.;eval_seconds=0.;checkpoint_io_seconds=0.;log_io_seconds=0.
    learn_blocks=[];last_block_seconds=0.;last_block_step=0;last_block_updates=0
    for step in range(1,cfg["train_slots"]+1):
        clock=time.perf_counter();actions=agent.select_actions(obs,infos)
        nxt,rewards,done,record=env.step(actions);next_infos=env.agent_infos()
        agent.observe_batch(obs,actions,rewards,nxt,done,infos,next_infos)
        metric.add(record);obs,infos=nxt,next_infos;learn_seconds+=time.perf_counter()-clock
        if step%1000==0 or step==cfg["train_slots"]:
            import torch
            if agent.device.type=="cuda":
                sync_started=time.perf_counter();torch.cuda.synchronize(agent.device);learn_seconds+=time.perf_counter()-sync_started
            learn_blocks.append({"start_step":last_block_step,"end_step":step,"slots":step-last_block_step,
                "learn_seconds":learn_seconds-last_block_seconds,"gradient_updates":agent.gradient_updates-last_block_updates,
                "replay":replay_structure(agent)})
            last_block_seconds=learn_seconds;last_block_step=step;last_block_updates=agent.gradient_updates
        if progress and step%100==0:progress.update(current=task["id"],learning_step=step,total_slots=cfg["train_slots"],phase="learning")
        if step%cfg["checkpoint_every"]==0:
            io_started=time.perf_counter()
            cp=save_checkpoint(ctx,task,agent,folder/f"checkpoints/step_{step:05}.pt");cps.append(cp)
            checkpoint_io_seconds+=time.perf_counter()-io_started
            env_before=tree_hash({"t":env.t,"queues":env.queues,"generated":env.generated_packets,
                "dropped":env.dropped_packets,"completed":env.completed_packets,"previous_load":env.previous_channel_load,
                "obs":obs,"infos":infos})
            def tick(e,s,total):
                if progress:progress.update(current=task["id"],learning_step=step,total_slots=cfg["train_slots"],
                    phase="checkpoint validation",validation_episode=e+1,validation_slot=s,validation_slots=total)
            evaluation,_=evaluate_policy(agent,vals,task["group"],cfg["validation_slots"],progress=tick)
            if env_before!=tree_hash({"t":env.t,"queues":env.queues,"generated":env.generated_packets,
                "dropped":env.dropped_packets,"completed":env.completed_packets,"previous_load":env.previous_channel_load,
                "obs":obs,"infos":infos}):raise AssertionError("validation changed live training environment")
            eval_seconds+=evaluation["wall_seconds"]
            validation_rows.append({"learning_step":step,**evaluation})
            io_started=time.perf_counter();write_json(folder/"checkpoint_validation.json",validation_rows)
            logs.append({"learning_step":step,"gradient_updates":agent.gradient_updates,"cumulative":metric.finish(env),
                         "network_hash":network_hash(agent),"validation_no_learning":True})
            write_json(folder/"training_log.json",logs);write_json(folder/"learning_timing_blocks.json",learn_blocks)
            log_io_seconds+=time.perf_counter()-io_started
            print(f"{task['id']} step={step}/{cfg['train_slots']} updates={agent.gradient_updates} validation={len(vals)}",flush=True)
    if agent.env_steps!=cfg["train_slots"] or initial==network_hash(agent) or not agent.gradient_updates:
        raise AssertionError("policy did not complete actual learning")
    if cfg["research_evidence"] and not done:raise AssertionError("formal continuous core must end at step30000")
    signed_write(taskfile,{"signature":ctx["signature"],"task":task,"status":"completed","restart_semantics":"completed hash match only"})
    files={p.relative_to(folder).as_posix():file_hash(p) for p in folder.rglob("*") if p.is_file() and p.name!="completed.json" and ".partial." not in p.name}
    return signed_write(marker,{"signature":ctx["signature"],"task":task,"train_slots":cfg["train_slots"],
        "checkpoints":cps,"files":files,"initial_network_hash":initial,"final_network_hash":network_hash(agent),
        "gradient_updates":agent.gradient_updates,"training":metric.finish(env),"learn_wall_seconds":learn_seconds,
        "checkpoint_evaluation_wall_seconds":eval_seconds,"total_wall_seconds":time.perf_counter()-started,
        "data_loading_seconds":data_loading_seconds,"initialization_seconds":initialization_seconds,
        "checkpoint_io_seconds":checkpoint_io_seconds,"log_io_seconds":log_io_seconds,
        "pipeline_wall_seconds":time.perf_counter()-pipeline_start,"learning_timing_blocks":learn_blocks,
        "final_replay":replay_structure(agent),"last_training_step_terminal":bool(done),
        "checkpoint_validation_episodes":len(cps)*len(vals),"research_evidence":cfg["research_evidence"]})


def evaluate_final(ctx,resume=False,device="cpu",progress=None):
    require_scientific_freeze(ctx,device);policies=[]
    for task in ctx["tasks"]:
        folder=ctx["root"]/"training"/task["id"];result=signed_read(folder/"completed.json",ctx["signature"])
        if result["task"]!=task or result["train_slots"]!=ctx["config"]["train_slots"]:raise ValueError("all policies must be complete")
        for name,h in result["files"].items():
            if file_hash(folder/name)!=h:raise ValueError("training/checkpoint artifact changed")
        policies.append((task,result["checkpoints"][-1]))
    completed=0
    for task,cp in policies:
        agent=load_checkpoint(ctx,task,cp,device)
        for e,name in enumerate(task["final_cores"]):
            path=ctx["root"]/"evaluation"/task["id"]/f"episode_{e:02}.json"
            if path.exists():
                result=signed_read(path,ctx["signature"])
                if not resume:raise FileExistsError("completed final episode exists; use --resume")
                if result["task"]!=task or result["checkpoint"]!=cp or result["core_id"]!=name:raise ValueError("evaluation task changed")
                if file_hash(path.with_suffix(".npz"))!=result["slots_sha256"]:raise ValueError("final slot records changed")
                completed+=1;continue
            trace,_,_=load_core(ctx["base"],name,pool=ctx["pool"])
            if progress:progress.update(current=f"{task['id']}:{name}",completed=completed,total=len(ctx["tasks"])*ctx["config"]["final_episodes"])
            evaluation,arrays=evaluate_policy(agent,[trace],task["group"],ctx["config"]["final_slots"],keep_slots=True)
            path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(".partial.npz")
            np.savez_compressed(temp,**arrays[0]);temp.replace(path.with_suffix(".npz"))
            signed_write(path,{"signature":ctx["signature"],"task":task,"core_id":name,"episode":e,"checkpoint":cp,
                "evaluation":evaluation,"slots_sha256":file_hash(path.with_suffix(".npz")),"research_evidence":ctx["config"]["research_evidence"]})
            completed+=1
    return {"completed_final_episodes":completed,"formal":ctx["config"]["research_evidence"]}
