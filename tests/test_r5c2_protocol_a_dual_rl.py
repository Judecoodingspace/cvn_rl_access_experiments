"""Both real recurrent learners: no mock optimizer or mocked evaluation behavior."""
from dataclasses import asdict,replace
from pathlib import Path
import copy
import sys
import uuid
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from cvn_rl.experiments.r5c2_controlled.data import generate_raw
from cvn_rl.experiments.r5c2_controlled.guidance import cache_dqi
from cvn_rl.experiments.r5c2_controlled.environment import ProtocolAEnv
from cvn_rl.experiments.r5c2_controlled.protocol import SOURCE_FAMILY,read_json
from cvn_rl.experiments.r5c2_controlled.rl.protocol import BACKBONES,CONFIG,RECIPES,tasks
from cvn_rl.experiments.r5c2_controlled.rl import engine


@pytest.fixture(scope="module")
def trace():
    from cvn_rl.experiments.r5c2_controlled.protocol import target_spec
    class Predictor:
        identity={"source_family":SOURCE_FAMILY,"weights_hash":"unit-only","target":target_spec(),"research_evidence":False}
        def predict_windows(self,f,u):return np.repeat(np.linspace(.2,.8,10)[None,:],len(u),axis=0)
    return cache_dqi(generate_raw(915021,700,10,"unit_dual").core,Predictor())[0]


@pytest.fixture
def folder():
    p=ROOT/"tmp"/("A_dual_unit_"+uuid.uuid4().hex);p.mkdir(parents=True);return p


def learner(backbone,trace):
    env=ProtocolAEnv(trace,"F");obs,infos=env.reset()
    agent=engine.initialized_agent(backbone,3,obs,"cpu",2)
    return agent,env,obs,infos


def advance(agent,env,obs,infos,slots):
    acts=[]
    for _ in range(slots):
        action=agent.select_actions(obs,infos);nxt,reward,done,_=env.step(action);following=env.agent_infos()
        agent.observe_batch(obs,action,reward,nxt,done,infos,following)
        obs,infos=nxt,following;acts.append(action)
    return obs,infos,np.stack(acts)


def replay_value_hash(agent):
    if hasattr(agent.replay,"streams"):
        value={k:[asdict(x) for x in rows] for k,rows in agent.replay.streams.items()}
    else:value=[asdict(x) for x in agent.replay.data]
    return engine.tree_hash(value)


@pytest.mark.parametrize("backbone",BACKBONES)
def test_real_learning_and_evaluation_do_not_change_future_training(backbone,trace):
    a,e,x,i=learner(backbone,trace);initial=engine.network_hash(a)
    x,i,_=advance(a,e,x,i,80)
    assert a.gradient_updates>0 and engine.network_hash(a)!=initial
    b,f,y,j=learner(backbone,trace);y,j,_=advance(b,f,y,j,80)
    assert engine.network_hash(a)==engine.network_hash(b)
    before=engine.learning_seal(a);memory=engine.tree_hash(asdict(a.snapshot_runtime_state()))
    replay=replay_value_hash(a);rng=engine.tree_hash(engine.capture_rng())
    result,_=engine.evaluate_policy(a,[trace,trace],"F",slots=240)
    assert result["runtime_and_global_rng_restored"] and result["no_learning_verified"]
    assert result["episodes"][0]["actions_hash"]==result["episodes"][1]["actions_hash"]
    assert engine.learning_seal(a)==before and replay_value_hash(a)==replay
    assert engine.tree_hash(asdict(a.snapshot_runtime_state()))==memory
    assert engine.tree_hash(engine.capture_rng())==rng
    assert e.t==80 and f.t==80
    x,i,aa=advance(a,e,x,i,24);y,j,bb=advance(b,f,y,j,24)
    np.testing.assert_array_equal(aa,bb);np.testing.assert_array_equal(x,y)
    assert engine.network_hash(a)==engine.network_hash(b)
    assert engine.tree_hash(a.optimizer.state_dict())==engine.tree_hash(b.optimizer.state_dict())
    assert replay_value_hash(a)==replay_value_hash(b)


@pytest.mark.parametrize("backbone",BACKBONES)
def test_failure_restores_memory_rng_and_learning_state(backbone,trace):
    a,e,x,i=learner(backbone,trace);advance(a,e,x,i,80)
    seal=engine.learning_seal(a);runtime=engine.tree_hash(asdict(a.snapshot_runtime_state()));rng=engine.tree_hash(engine.capture_rng())
    bad=replace(trace,dqi_metadata={"protocol_A_raw_source":"other-source"})
    with pytest.raises(ValueError,match="source"):
        engine.evaluate_policy(a,[trace,bad],"F",slots=240)
    assert engine.learning_seal(a)==seal and engine.tree_hash(asdict(a.snapshot_runtime_state()))==runtime
    assert engine.tree_hash(engine.capture_rng())==rng


def unit_ctx(folder,backbone):
    task={"id":f"unit_{backbone}","backbone":backbone,"group":"F","policy_seed":3,"condition":"C00",
          "train_core":"unit_train","validation_cores":["unit_validation"],"final_cores":["unit_final"]}
    return {"signature":"unit-lifecycle-only","root":folder,"config":{"research_evidence":False,"torch_threads":2,
            "train_slots":160,"checkpoint_every":80,"validation_slots":240,"final_slots":240,"final_episodes":1},
            "base":{},"pool":({}, {"pool_signature":"unit-only"}),
            "model":{"identity_hash":"unit-model","weights_hash":"unit-weights","scaler":{"hash":"unit-scaler"},
                     "reference_mbps":1.},"tasks":[task]},task


@pytest.mark.parametrize("backbone",BACKBONES)
def test_strict_checkpoint_roundtrip_memory_and_wrong_identity(backbone,trace,folder):
    ctx,task=unit_ctx(folder,backbone);agent,env,obs,infos=learner(backbone,trace)
    advance(agent,env,obs,infos,80)
    record=engine.save_checkpoint(ctx,task,agent,folder/"policy.pt")
    loaded=engine.load_checkpoint(ctx,task,record)
    assert engine.network_hash(loaded)==engine.network_hash(agent)
    assert engine.tree_hash(asdict(loaded.snapshot_runtime_state()))==engine.tree_hash(asdict(agent.snapshot_runtime_state()))
    a,_=engine.evaluate_policy(agent,[trace],"F",240);b,_=engine.evaluate_policy(loaded,[trace],"F",240)
    assert a["episodes"][0]["actions_hash"]==b["episodes"][0]["actions_hash"]
    for changed in ({**task,"group":"P"},{**task,"backbone":BACKBONES[1-BACKBONES.index(backbone)]}):
        with pytest.raises(ValueError,match="mismatch"):engine.load_checkpoint(ctx,changed,record)
    altered=copy.deepcopy(ctx);altered["model"]["reference_mbps"]=2.
    with pytest.raises(ValueError,match="mismatch"):engine.load_checkpoint(altered,task,record)
    p=folder/record["path"];p.write_bytes(p.read_bytes()+b"modified")
    with pytest.raises(ValueError,match="hash"):engine.load_checkpoint(ctx,task,record)


@pytest.mark.parametrize("backbone",BACKBONES)
def test_task_learning_validation_final_logs_and_resume(backbone,trace,folder,monkeypatch):
    ctx,task=unit_ctx(folder,backbone)
    visited=[]
    def load(*args,**kwargs):visited.append(args[1]);return trace,{},{}
    monkeypatch.setattr(engine,"load_core",load)
    result=engine.train_task(ctx,task)
    assert result["gradient_updates"]>0 and len(result["checkpoints"])==2
    assert result["checkpoint_validation_episodes"]==2 and result["training"]["packet_bits_conserved"]
    assert "unit_final" not in visited
    assert engine.train_task(ctx,task,resume=True)==result
    evaluated=engine.evaluate_final(ctx)
    assert evaluated["completed_final_episodes"]==1 and "unit_final" in visited
    case=read_json(folder/"evaluation"/task["id"]/"episode_00.json")
    metric=case["evaluation"]["episodes"][0]
    assert metric["goodput_mbps"]==pytest.approx(metric["served_bits"]/.240/1e6)
    assert metric["total_channel_slots"]==2400
    assert metric["pu_access_violation_rate"]==pytest.approx(metric["pu_access_violation_count"]/max(metric["transmitted_count"],1))
    assert metric["packet_count_conserved"] and engine.evaluate_final(ctx,resume=True)==evaluated


def test_dual_roster_counts_and_legacy_recipes():
    cfg=read_json(ROOT/CONFIG);roster=tasks(cfg)
    assert len(roster)==20 and len({t["id"] for t in roster})==20
    assert len(roster)*(30000//1000)*10==6000
    assert sum(len(t["final_cores"]) for t in roster)==100
    for p in range(1,6):
        chosen=[t for t in roster if t["policy_seed"]==p]
        assert len(chosen)==4 and len({t["train_core"] for t in chosen})==1
        assert len({tuple(t["validation_cores"]) for t in chosen})==1
    assert RECIPES["proposed_esn_ddqn"]["learning_rate"]==.003
    assert RECIPES["proposed_esn_ddqn"]["q_head"]=="linear"
    assert RECIPES["lstm_ddqn"]["sequence_length"]==32 and RECIPES["lstm_ddqn"]["burn_in"]==8


def test_formal_learning_blocked_before_scientific_freeze(folder):
    ctx,task=unit_ctx(folder,"proposed_esn_ddqn");ctx["config"]["research_evidence"]=True
    with pytest.raises(RuntimeError,match="freeze"):engine.train_task(ctx,task)
    assert not (folder/"training").exists()


def test_completed_input_gate_is_not_overwritten_after_document_update(folder):
    import importlib.util
    from cvn_rl.experiments.r5c2_controlled.protocol import write_json,file_hash
    spec=importlib.util.spec_from_file_location("A_preparation_cli",ROOT/"scripts/r5c2_dqi_snr_ar_A_v1.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    write_json(folder/"data/rl_pool/prepared.json",{"scope":"unit"})
    gate=folder/"interface_validation.json";write_json(gate,{"execution_signature":"historical-input-execution"})
    h=file_hash(gate)
    with pytest.raises(RuntimeError,match="preserve"):
        module.validation({"root":folder,"signature":"new-RL-execution"})
    assert file_hash(gate)==h


def synthetic_pilot_rows(cfg):
    from cvn_rl.experiments.r5c2_controlled.rl.pilot import forecast_policy
    rows=[]
    for task in tasks(cfg):
        if task["policy_seed"]!=1:continue
        blocks=[{"start_step":i*1000,"end_step":(i+1)*1000,"slots":1000,"learn_seconds":1.} for i in range(10)]
        blocks += [{"start_step":10000,"end_step":11000,"slots":1000,"learn_seconds":3.},
                   {"start_step":11000,"end_step":12000,"slots":1000,"learn_seconds":3.}]
        result={"learning_timing_blocks":blocks,"checkpoints":[{},{}],"checkpoint_evaluation_wall_seconds":20.,
            "checkpoint_io_seconds":.2,"log_io_seconds":.2,"data_loading_seconds":1.,"initialization_seconds":1.,
            "research_evidence":False,"train_slots":12000,"last_training_step_terminal":False,
            "final_replay":{"capacity":100000,"length":100000,"candidate_count":99610},"gradient_updates":2990,
            "initial_network_hash":"initial","final_network_hash":"trained","checkpoint_validation_episodes":20,
            "training":{"packet_bits_conserved":True}}
        profile={"slots":1000,"evaluation_seconds":5.,"record_io_seconds":.05,"core_load_seconds":1.,
                 "record_bytes":1000,"checkpoint_bytes_mean":2000.}
        rows.append({"task":task,"result":result,"profile":profile,"checkpoint_roundtrip_verified":True,
                     "forecast_per_policy":forecast_policy(result,profile,cfg)})
    return rows


def test_forecast_uses_capacity_crossing_rates_and_all_evaluation_budget():
    from cvn_rl.experiments.r5c2_controlled.rl.pilot import summarize_forecast,forecast_policy
    cfg=read_json(ROOT/CONFIG);rows=synthetic_pilot_rows(cfg);f=rows[0]["forecast_per_policy"]
    assert f["learning_seconds"]==70. and f["checkpoint_validation_seconds"]==300.
    assert f["final_evaluation_seconds"]==125.
    total=summarize_forecast(rows,cfg)
    assert total["component_seconds"]["learning_seconds"]==1400
    assert total["component_seconds"]["checkpoint_validation_seconds"]==6000
    assert total["checkpoint_validation_slots"]==6000000 and total["final_scored_slots"]==500000
    changed=copy.deepcopy(rows[0]["result"]);changed["learning_timing_blocks"]=changed["learning_timing_blocks"][:10]
    with pytest.raises(ValueError,match="capacity-crossing"):forecast_policy(changed,rows[0]["profile"],cfg)


def test_freeze_requires_valid_gates_and_rejects_tampering(folder,monkeypatch):
    from cvn_rl.experiments.r5c2_controlled.rl import pilot
    from cvn_rl.experiments.r5c2_controlled.rl.protocol import signed_write
    cfg=read_json(ROOT/CONFIG);rows=synthetic_pilot_rows(cfg)
    ctx={"root":folder,"signature":"unit-science-freeze","config":{**cfg,"torch_threads":2},
         "tasks":tasks(cfg),"recipes":RECIPES,"sources":{},"input_artifacts":{}}
    monkeypatch.setattr(pilot,"verify_inputs",lambda *_args,**_kwargs:{"verified":"unit"})
    runtime=pilot.runtime_identity("cpu",2)
    data={"signature":ctx["signature"],"passed":True,"design":pilot.PILOT,"runtime":runtime,
        "rows":rows,"forecast":pilot.summarize_forecast(rows,cfg),"pilot_files":{},"formal_final_evaluation_performed":False}
    for name,payload in (("task_manifest.json",{"tasks":ctx["tasks"]}),
                         ("lifecycle_validation.json",{"passed":True}), ("pilot.json",data)):
        signed_write(folder/name,{"signature":ctx["signature"],**payload})
    with pytest.raises(FileNotFoundError):pilot.freeze_science(ctx,"cpu")
    pilot.runtime_preflight(ctx,"cpu")
    frozen=pilot.freeze_science(ctx,"cpu")
    assert len(frozen["gate_files"])==4 and frozen["policy_count"]==20
    engine.require_scientific_freeze(ctx,"cpu")
    signed_write(folder/"lifecycle_validation.json",{"signature":ctx["signature"],"passed":False})
    with pytest.raises(ValueError,match="changed"):engine.require_scientific_freeze(ctx,"cpu")


def test_pilot_rejects_capacity_failure_and_performance_selected_design(folder):
    from cvn_rl.experiments.r5c2_controlled.rl import pilot
    cfg=read_json(ROOT/CONFIG);rows=synthetic_pilot_rows(cfg)
    ctx={"config":{**cfg,"torch_threads":2}}
    p={"passed":True,"design":pilot.PILOT,"runtime":{"torch_threads":2},"rows":rows,
       "forecast":pilot.summarize_forecast(rows,cfg),"formal_final_evaluation_performed":False}
    pilot.validate_pilot_result(ctx,p)
    altered=copy.deepcopy(p);altered["rows"][0]["result"]["final_replay"]["length"]=90000
    with pytest.raises(ValueError,match="capacity"):pilot.validate_pilot_result(ctx,altered)
    altered=copy.deepcopy(p);altered["formal_final_evaluation_performed"]=True
    with pytest.raises(ValueError,match="design"):pilot.validate_pilot_result(ctx,altered)
