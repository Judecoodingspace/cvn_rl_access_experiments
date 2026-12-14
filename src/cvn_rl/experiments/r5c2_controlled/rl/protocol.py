"""Separate execution identities/tasks; never change fitted preparation identities."""
from __future__ import annotations
import copy
import csv
from pathlib import Path
from ..protocol import ROOT,DOC,LEGACY,STATE_A,resolve,project_path,read_json,write_json,file_hash,digest,check_old_frozen_sources
from ..pool import check_content,load_pool

CONFIG="configs/r2_r05c02_dqi_snr_ar_A_dual_rl_v1.json"
BACKBONES=["proposed_esn_ddqn","lstm_ddqn"]
ALIASES={"proposed_esn_ddqn":"ESN","lstm_ddqn":"LSTM"}
RECIPES={
    "proposed_esn_ddqn":{"learning_rate":.003,"gamma":.97,"q_head":"linear",
        "reservoir_size":128,"reservoir_leak":.35,"reservoir_radius":.85},
    "lstm_ddqn":{"hidden_size":128,"sequence_length":32,"burn_in":8,"learning_rate":.001,"warmup":512,"batch_size":128}}


def tasks(cfg):
    rows=[]
    for backbone in cfg["backbones"]:
        for group in cfg["groups"]:
            for p in cfg["policy_seeds"]:
                rows.append({"id":f"{ALIASES[backbone]}_{group}_p{p}","backbone":backbone,"group":group,"policy_seed":p,
                    "condition":"C00" if group=="F" else "B00","train_core":f"train_p{p}",
                    "validation_cores":[f"validation_p{p}_e{e:02}" for e in range(cfg["validation_episodes"])],
                    "final_cores":[f"final_p{p}_e{e:02}" for e in range(cfg["final_episodes"])]})
    return rows


def rl_sources(base):
    source=copy.deepcopy(base["sources"])
    files=list(Path(__file__).parent.glob("*.py"))+[ROOT/p for p in (
        "scripts/r5c2_dqi_snr_ar_A_dual_rl_v1.py","scripts/run_r5c2_dqi_snr_ar_A_dual_rl_v1.ps1",
        "scripts/monitor_r5c2_dqi_snr_ar_A_dual_rl_v1.ps1","tests/test_r5c2_protocol_a_dual_rl.py",
        "src/cvn_rl/agents/shared_multi.py","src/cvn_rl/agents/torch_agents.py",
        "src/cvn_rl/agents/base.py","src/cvn_rl/agents/fixed.py")]
    for p in files:
        if p.is_file():source[p.relative_to(ROOT).as_posix()]=file_hash(p)
    return source


def verify_backbone_background(base):
    with (LEGACY/"tables/final_checkpoint_results.csv").open(encoding="utf-8-sig") as stream:
        rows=[r for r in csv.DictReader(stream) if r["scenario"]=="M10_N10_competitive" and r["agent"] in BACKBONES]
    for backbone in BACKBONES:
        chosen=[r for r in rows if r["agent"]==backbone]
        if {int(r["seed"]) for r in chosen}!={1,2,3,4,5}:raise ValueError("missing old backbone rows")
        for row in chosen:
            if row["state_feature_signature"].split("|")!=STATE_A:raise ValueError("backbone observation mismatch")
            if {k:float(row[k]) for k in base["background"]["action_mask_thresholds"]}!=base["background"]["action_mask_thresholds"]:
                raise ValueError("backbone mask mismatch")
    if base["background"]["agent_settings"]["lstm_ddqn"]!={
        "hidden_size":128,"sequence_length":32,"burn_in":8,"learning_rate":.001,"warmup":512}:
        raise ValueError("old LSTM recipe changed")
    return {"backbones":BACKBONES,"seeds_checked_per_backbone":5,"dimension":66,"masks_match":True}


def resolve_rl(path=CONFIG,overrides=None):
    cfg=read_json(project_path(path))
    if overrides:cfg.update(copy.deepcopy(overrides))
    if cfg["version"]!="protocol_A_dual_nominal_RL_v1" or cfg["backbones"]!=BACKBONES or cfg["groups"]!=["F","P"]:
        raise ValueError("wrong dual-backbone nominal protocol")
    fixed={"policy_seeds":[1,2,3,4,5],"train_slots":30000,"checkpoint_every":1000,
           "validation_episodes":10,"validation_slots":1000,"final_episodes":5,"final_slots":5000,"warmup_slots":0}
    if cfg["research_evidence"] and any(cfg[k]!=v for k,v in fixed.items()):raise ValueError("formal nominal budget changed")
    if cfg["warmup_slots"]!=0 or not cfg["policy_seeds"] or len(set(cfg["policy_seeds"]))!=len(cfg["policy_seeds"]):
        raise ValueError("invalid seeds/warmup")
    for k in ("train_slots","checkpoint_every","validation_episodes","validation_slots","final_episodes","final_slots","torch_threads"):
        if not isinstance(cfg[k],int) or cfg[k]<1:raise ValueError("positive integer budgets required")
    if cfg["train_slots"]%cfg["checkpoint_every"]:raise ValueError("last step must be checkpoint")
    base=resolve(cfg["input_config"]);root=project_path(cfg["output_root"])
    if root==base["root"] or not (root.is_relative_to(ROOT/"results/revision_round2") or root.is_relative_to(ROOT/"tmp")):
        raise ValueError("independent lifecycle output required")
    model=read_json(base["root"]/"models/T00/model_meta.json");check_content_model(model)
    lr,p=load_pool(base,model)
    gates={name:file_hash(base["root"]/name) for name in (
        "data/labels/prepared.json","models/T00/model_meta.json","models/T00/predictor.pt","data/rl_pool/prepared.json",
        "nominal_input_preflight.json","diagnostics/transfer_T00.json","interface_validation.json")}
    sources=rl_sources(base);roster=tasks(cfg);background=verify_backbone_background(base)
    spec={"config":cfg,"sources":sources,"recipes":RECIPES,"tasks":roster,
          "input_predictor_signature":base["predictor_signature"],"model_identity_hash":model["identity_hash"],
          "pool_signature":p["pool_signature"],"input_artifacts":gates,"background_check":background}
    return {**spec,"signature":digest(spec),"root":root,"base":base,"pool":(lr,p),"model":model}


def check_content_model(model):
    if model.get("identity_hash")!=digest({k:v for k,v in model.items() if k!="identity_hash"}):raise ValueError("model metadata changed")


def verify_inputs(ctx,full=True):
    from ..data import load_prepared
    from ..pool import load_predictor
    base=ctx["base"];lr,p=load_prepared(base);predictor=load_predictor(base,"cpu")
    pool=load_pool(base,predictor.identity,verify_all=full)
    pre=read_json(base["root"]/"nominal_input_preflight.json");check_content(pre)
    diag=read_json(base["root"]/"diagnostics/transfer_T00.json");check_content(diag)
    old_validation=read_json(base["root"]/"interface_validation.json")
    original=pool[1]["execution_signature_at_creation"]
    if not pre["passed"] or not old_validation["passed"] or pre["spec"]["execution_signature"]!=original:
        raise ValueError("original input gates missing or inconsistent")
    if old_validation["execution_signature"]!=original or diag["spec"]["execution_signature"]!=original:
        raise ValueError("original input gate provenance changed")
    if pre["spec"]["pool_signature"]!=pool[1]["pool_signature"] or \
       pre["spec"]["validation_hash"]!=ctx["input_artifacts"]["interface_validation.json"] or \
       pre["spec"]["diagnostics_hash"]!=ctx["input_artifacts"]["diagnostics/transfer_T00.json"]:
        raise ValueError("original input gate dependencies changed")
    if not p["research_evidence"] or not predictor.identity["research_evidence"] or not pool[1]["research_evidence"]:
        raise ValueError("formal input artifacts required")
    for name,h in ctx["input_artifacts"].items():
        if file_hash(base["root"]/name)!=h:raise ValueError("input changed during execution")
    return {"labels_and_model_verified":True,"pool_files_verified":full,"unique_input_cores":len(pool[1]["entries"]),
            "historical_input_execution_signature":original,"current_RL_execution_signature":ctx["signature"],
            "source_compatible_without_retraining":True,"old_frozen_sources":check_old_frozen_sources()}


def signed_write(path,payload):
    payload={**payload,"content_hash":digest(payload)};write_json(path,payload);return payload


def signed_read(path,signature=None):
    p=read_json(path);check_content(p)
    if signature and p["signature"]!=signature:raise ValueError("execution identity changed")
    return p


def prepare_tasks(ctx,resume=False):
    verify=verify_inputs(ctx);path=ctx["root"]/"task_manifest.json"
    if path.exists():
        old=signed_read(path,ctx["signature"])
        if not resume:raise FileExistsError("task manifest exists; use --resume")
        return old
    n=len(ctx["tasks"]);cfg=ctx["config"]
    return signed_write(path,{"signature":ctx["signature"],"research_evidence":cfg["research_evidence"],
        "tasks":ctx["tasks"],"recipes":RECIPES,"policy_count":n,"unique_input_cores":80,
        "checkpoint_validation_episodes":n*(cfg["train_slots"]//cfg["checkpoint_every"])*cfg["validation_episodes"],
        "final_episodes":n*cfg["final_episodes"],"input_verification":verify,
        "legacy_preparation_policy_projection":ctx["pool"][1]["expected_new_RL_policies"],
        "sources":ctx["sources"],"input_artifacts":ctx["input_artifacts"],"science_freeze_required":True})
