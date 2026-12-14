"""Torch-free identities, source checks, and protocol-A configuration."""
from __future__ import annotations

import copy
import csv
import hashlib
import json
from pathlib import Path
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parents[4]
DOC = ROOT / "revision_round2/review_comments/action_plans/r5c2/design/controlled_extension_v1"
LEGACY = ROOT / "results/e4_n10_pilot/20260805_232538_multi_vehicle_baseline_comparison_run"
SOURCE_FAMILY = "legacy_n10_snr_ar_protocol_A_v1"
FEATURES = ["snr_q10_db", "rss_q10_dbm", "bandwidth_mhz", "cci_proxy"]
STATE_A = ["delta","fresh_dqi","theta","queue_occupancy","hol_age","previous_channel_load",
           "vehicle_context","dqi_available","prediction_available","sensing_available","power_cap","dqi_age"]
DEFAULT_CONFIG = "configs/r2_r05c02_dqi_snr_ar_A_v1.json"
RECIPE = {"hidden_size":128,"num_layers":1,"attention_size":128,"dropout":.1,"batch_size":128,
          "learning_rate":.001,"weight_decay":1e-5,"epochs":40,"patience":8,"gradient_clip":5.,"seed":20260710}
RL_BUDGET = {"policy_seeds":[1,2,3,4,5],"train_slots":30000,"checkpoint_every":1000,
             "validation_episodes":10,"validation_slots":1000,"final_episodes":5,"final_slots":5000}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
                                     allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def array_hash(values):
    import numpy as np
    h = hashlib.sha256()
    for key, value in sorted(values.items()):
        a = np.asarray(value)
        h.update(key.encode()); h.update(str(a.dtype).encode()); h.update(str(a.shape).encode())
        h.update(np.ascontiguousarray(a).view(np.uint8))
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def project_path(path):
    p = Path(path)
    return (p if p.is_absolute() else ROOT / p).resolve()


def write_json(path, value):
    p = project_path(path)
    if not p.is_relative_to(ROOT):
        raise ValueError("output must stay inside workspace")
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".partial")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(p)


def target_spec(target_id="T00", qv=.1, qt=.1, horizon=100, delay=5.):
    if not 0 <= qv <= 1 or not 0 <= qt <= 1 or horizon not in (50, 100, 200) or delay <= 0:
        raise ValueError("invalid target definition")
    return dict(target_id=target_id, vehicle_quantile=qv, time_quantile=qt,
                horizon_samples=horizon, delay_max_ms=delay, delay_beta_ms=2., packet_size_bits=32000.)


def targets():
    definitions = [(.1,.1,100,5),(.05,.1,100,5),(.2,.1,100,5),(.1,.05,100,5),(.1,.2,100,5),
                   (.1,.1,50,5),(.1,.1,200,5),(.1,.1,100,2.5),(.1,.1,100,10),
                   (.1,.05,200,5),(.1,.2,50,5)]
    return {f"T{i:02}": target_spec(f"T{i:02}", *values) for i, values in enumerate(definitions)}


def legacy_config(vehicles=10):
    frozen = read_json(LEGACY / "config.frozen.json")
    scenario = next(x for x in frozen["scenarios"] if x["name"] == "M10_N10_competitive")
    cfg = copy.deepcopy(frozen)
    cfg.update(num_channels=10, num_vehicles=vehicles, hidden_lookahead_slots=0)
    cfg["traffic"] = {**cfg["traffic"], **scenario["traffic"]}
    cfg["packet_traffic"] = {**cfg["packet_traffic"], **scenario["packet_traffic"]}
    with (LEGACY / "tables/final_checkpoint_results.csv").open(encoding="utf-8-sig") as stream:
        row = next(r for r in csv.DictReader(stream)
                   if r["scenario"] == scenario["name"] and r["agent"] == "ddqn_no_esn")
    cfg["state_features"] = row["state_feature_signature"].split("|")
    if cfg["state_features"]!=STATE_A:raise ValueError("legacy field order changed")
    cfg["underlay_rate_model"] = "legacy_v1"
    cfg["mask_policy_version"] = "legacy_v1"
    cfg["action_mask_thresholds"] = {k: float(row[k]) for k in
        ("sensing_idle_min", "overlay_theta_min", "underlay_power_cap_min", "underlay_theta_min")}
    cfg["channel"]["quality_family"] = "ar1"
    cfg["channel"]["ar_coefficients"] = None
    cfg["module_variant"] = "full"
    return cfg


def check_old_frozen_sources():
    root = ROOT / "results/revision_round2/r2_r05c02_dqi_utility_gate_v1"
    prep, frozen = read_json(root / "prepared.json"), read_json(root / "utility_frozen.json")
    expected = {**prep["source_hashes"], **frozen["gate_files"]}
    changed = [p for p, h in expected.items() if not project_path(p).is_file() or file_hash(project_path(p)) != h]
    if changed:
        raise ValueError(f"old frozen dependencies changed: {changed}")
    return {"checked": len(expected), "changed": []}


def source_hashes():
    files = list(Path(__file__).parent.glob("*.py")) + [
        ROOT / "scripts/r5c2_dqi_snr_ar_A_v1.py", ROOT / "tests/test_r5c2_protocol_a.py",
        ROOT / "scripts/run_r5c2_dqi_snr_ar_A_v1.ps1", ROOT / "scripts/monitor_r5c2_dqi_snr_ar_A_v1.ps1",
        DOC / "contract.md", DOC / "implementation_plan.md", DOC / "decision_record.json",
        LEGACY / "config.frozen.json", LEGACY / "tables/final_checkpoint_results.csv"]
    for rel in ("simulation/multi_traces.py", "simulation/multi_env.py", "simulation/traffic.py",
                "simulation/dqi_labels.py", "simulation/rate_model.py", "simulation/state_builder.py",
                "simulation/actions.py", "predictors/attention_lstm.py"):
        files.append(ROOT / "src/cvn_rl" / rel)
    return {p.relative_to(ROOT).as_posix(): file_hash(p) for p in files if p.is_file()}


def predictor_identity(cfg, background, sources):
    """Fit identity excludes RL orchestration, tests, prose, and output location.

    Coarse file dependencies are deliberately conservative: edits in protocol,
    data, or model implementation still invalidate fitted artifacts. Old
    interface signatures are never migrated or rewritten automatically.
    """
    names={"protocol.py","data.py","models.py","multi_traces.py","traffic.py",
           "dqi_labels.py","attention_lstm.py","config.frozen.json","final_checkpoint_results.csv"}
    selected={p:h for p,h in sources.items() if Path(p).name in names}
    keys=("source_family","research_evidence","history_slots","future_slots","label_vehicles",
          "channels","label_slots","stride","reference_quantile","targets","split_seeds","recipe")
    return {"version":"protocol_A_predictor_identity_v1","config":{k:cfg[k] for k in keys},
            "sources":selected,"background":background,"target":targets()["T00"]}


def pool_tasks(budget):
    """Episode indices are zero based, matching the old runner's range()."""
    result=[]
    for p in budget["policy_seeds"]:
        result.append({"id":f"train_p{p}","kind":"train","policy_seed":p,"episode":None,
                       "seed":p,"slots":budget["train_slots"]})
        for kind,count,slots,base,mult,offset in (
            ("validation",budget["validation_episodes"],budget["validation_slots"],1000003,10007,97),
            ("final",budget["final_episodes"],budget["final_slots"],2000033,20011,193)):
            for e in range(count):
                result.append({"id":f"{kind}_p{p}_e{e:02}","kind":kind,"policy_seed":p,"episode":e,
                               "seed":base+p*mult+e*offset,"slots":slots})
    return result


def resolve(path=DEFAULT_CONFIG, overrides=None):
    cfg = read_json(project_path(path))
    if overrides:
        cfg.update(copy.deepcopy(overrides))
    if cfg["version"] != "r5c2_A_interfaces_v1" or cfg["history_slots"] != 200 or cfg["future_slots"] != 200:
        raise ValueError("wrong protocol/time interface")
    if cfg["label_vehicles"] != 15 or cfg["channels"] != 10 or cfg["source_family"] != SOURCE_FAMILY:
        raise ValueError("wrong source/collection")
    if cfg["targets"] != ["T00"] or cfg["recipe"] != RECIPE:
        raise ValueError("nominal target or fixed predictor recipe changed")
    if cfg["label_slots"] < 200 or cfg["stride"] != 10 or cfg["reference_quantile"] != .95:
        raise ValueError("invalid data settings")
    root = project_path(cfg["output_root"])
    if not (root.is_relative_to(ROOT / "results/revision_round2") or root.is_relative_to(ROOT / "tmp")):
        raise ValueError("independent output required")
    if cfg["research_evidence"] and (cfg["label_slots"] != 50000 or cfg["split_seeds"] != {
        "train":list(range(1001,1021)),"val":list(range(2001,2006)),"test":list(range(3001,3006))}):
        raise ValueError("formal data cannot use smoke budgets")
    cfg.setdefault("rl_budget",copy.deepcopy(RL_BUDGET))
    budget=cfg["rl_budget"]
    if cfg["research_evidence"] and budget!=RL_BUDGET:
        raise ValueError("formal RL budget must inherit the old protocol")
    if set(budget)!=set(RL_BUDGET) or not budget["policy_seeds"] or len(set(budget["policy_seeds"]))!=len(budget["policy_seeds"]):
        raise ValueError("invalid RL task budget")
    if any(not isinstance(v,int) or v<1 for k,v in budget.items() if k!="policy_seeds") or any(not isinstance(p,int) or p<1 for p in budget["policy_seeds"]):
        raise ValueError("RL budgets/seeds must be positive integers")
    if budget["train_slots"]%budget["checkpoint_every"]:
        raise ValueError("final step must be a checkpoint")
    background = legacy_config()
    sources = source_hashes()
    identity = {"config":cfg,"sources":sources,"background":background,"targets":{k:targets()[k] for k in cfg["targets"]}}
    predictor=predictor_identity(cfg,background,sources)
    return {**identity,"signature":digest(identity),"predictor_signature":digest(predictor),
            "predictor_identity":predictor,"root":root,"source_family":SOURCE_FAMILY,
            "pool_tasks":pool_tasks(budget)}


def validate_manifest_files(root, files):
    for rel, expected in files.items():
        p = Path(root) / rel
        if not p.is_file() or file_hash(p) != expected:
            raise ValueError(f"artifact missing/changed: {p}")


@contextmanager
def writer_lock(root):
    """OS lock released even if an interface-stage process is interrupted."""
    import os
    root=project_path(root); root.mkdir(parents=True,exist_ok=True)
    with (root/"interface_writer.lock").open("a+b") as stream:
        stream.seek(0)
        if not stream.read(1): stream.write(b"0"); stream.flush()
        stream.seek(0)
        if os.name=="nt":
            import msvcrt
            try: msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
            except OSError as error: raise RuntimeError("another writer owns this output") from error
            try: yield
            finally: stream.seek(0); msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            try: yield
            finally: fcntl.flock(stream.fileno(),fcntl.LOCK_UN)
