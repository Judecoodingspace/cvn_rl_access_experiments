"""Short W4 diagnostics using sealed pilot predictors and non-RL actions."""
import gc
import hashlib
from pathlib import Path
import numpy as np
from . import protocol
from .data import _inside, _validate_manifest
from .matched_occupancy import MatchedOccupancy
from .predictors import parameter_hash
from .physics_stream import physical_entry, StreamingPhysics
from .guidance import GuidanceEngine
from .environment import Environment, DiagnosticSelector
from .validation_w3 import load_dqi, quantiles


def parent_root(path):
    path=(protocol.ROOT/path).resolve()
    if path.parent != protocol.ROOT/"tmp" or not path.name.startswith("r5c5_preflight_v1"):
        raise ValueError("read-only models must come from isolated pilot root")
    old=protocol.read_json(path/"resolved_protocol.json")
    protocol.verify_protected(old["protected_hashes"])
    return path


def load_occupancy(source, entry, device):
    source=parent_root(Path(source))
    folder=source/"models/pilot/occupancy_markov"
    completed=protocol.read_json(folder/"completed.json")
    folder=_inside(folder/completed["attempt"],source)
    if protocol.file_hash(folder/"training_manifest.json") != completed["manifest_sha256"]:
        raise ValueError("read-only occupancy completion mismatch")
    _validate_manifest(folder,protocol.read_json(folder/"training_manifest.json"))
    return MatchedOccupancy(folder,entry,device=device,allow_pilot=True)


def check(value, *, dqi_root, occupancy_root):
    if value["entry"]["execution_scope"]!="pilot":
        raise ValueError("W4 requires isolated pilot root")
    root=protocol.output_root(value["entry"])
    parents=[parent_root(Path(p)) for p in (dqi_root,occupancy_root)]
    index=protocol.read_json(parents[0]/"models/pilot/model_index.json")
    data_parents=set()
    for item in index["models"].values():
        meta=protocol.read_json(_inside(parents[0]/item["attempt"],parents[0])/"model_meta.json")
        dataset=(protocol.ROOT/meta["source_dataset"]).resolve()
        candidates=[p for p in dataset.parents if p.parent==protocol.ROOT/"tmp" and p.name.startswith("r5c5_preflight_v1")]
        if len(candidates)!=1:
            raise ValueError("DQI source dataset outside isolated namespace")
        data_parents.add(parent_root(candidates[0]))
    guarded_parents=list(dict.fromkeys(parents+sorted(data_parents)))
    # Guard every parent artifact, including training logs/metadata, not only weights.
    guarded={str(p.relative_to(protocol.ROOT)):protocol.file_hash(p)
             for parent in guarded_parents for p in parent.rglob("*") if p.is_file()}
    import torch
    torch.set_num_threads(value["entry"]["execution"]["cpu_threads"]["server"])
    matched=load_occupancy(occupancy_root,value["entry"],value["devices"]["server"])
    matched_hash=parameter_hash(matched.model)
    cases=[("ideal_n10m10_priority",10,10,"competitive",0,True,"priority_winner",300),
           ("finite_n10m10_priority",10,10,"competitive",0,False,"priority_winner",300),
           ("ideal_n30m30_backoff",30,30,"competitive",0,True,"slotted_random_backoff",300)]
    cases += [(f"finite_n30m30_backoff_stack{s}",30,30,"competitive",s,False,"slotted_random_backoff",300)
              for s in value["entry"]["stack_delay_scan"]["values_us"]]
    cases += [("finite_n30m45_abundant",30,45,"abundant",0,False,"priority_winner",300),
              ("finite_n50m40_priority",50,40,"competitive",0,False,"priority_winner",300),
              ("finite_n10m10_deadline",10,10,"competitive",0,False,"priority_winner",1200)]
    budgets=dict(aggregation=80,cap=100,dqi=300,occupancy=150,rx=30)
    results=[]
    for cid,n,m,regime,stack,ideal,mode,duration in cases:
        predictor=load_dqi(parents[0],value["entry"],m,value["devices"]["server"])
        frozen_hash=parameter_hash(predictor.model)
        stream=StreamingPhysics(physical_entry(value["entry"],m,regime),600123,320,n,"test",0,256)
        physics_hash=hashlib.sha256()
        env=None
        for chunk in stream:
            for key,array in sorted(chunk.arrays.items()):
                physics_hash.update(key.encode())
                physics_hash.update(str((array.shape,array.dtype.str)).encode())
                physics_hash.update(array.tobytes())
            for i in range(chunk.slots):
                row={k:a[i] for k,a in chunk.arrays.items()}
                if env is None:
                    g=GuidanceEngine(value["entry"],row["position_m"],row["velocity_m_s"],stream.pu,
                        predictor,matched,budgets,stack_delay_us=stack,ideal=ideal)
                    env=Environment(g,DiagnosticSelector(),duration,mac_mode=mode,seed=600123,
                                    r_ref=predictor.meta["preprocessing"]["r_ref_mbps"])
                env.step(row,chunk.start_slot+i)
        env.finish()
        assert parameter_hash(predictor.model)==frozen_hash and parameter_hash(matched.model)==matched_hash
        keys=[(g["start_us"]//1000,g["channel"]) for g in env.grants]
        assert len(keys)==len(set(keys)),"multiple channel grants in one slot"
        for grant in env.grants:
            decision=env.decisions[grant["decision_id"]-1]
            assert decision["complete_us"]<=grant["start_us"]<grant["end_us"]
            assert grant["served_bits"]<=grant["rate_mbps"]*(grant["end_us"]-grant["start_us"])+1e-6
        for d in env.decisions:
            assert d["release_us"]<=d["start_us"]<=d["projected_finish_us"]
            if d["status"]=="deadline_miss":
                assert all(a["decision_id"]!=d["decision_id"] for a in env.mac.attempts)
        for worker in [env.g.server,*env.g.vt]:
            assert all(a["finish_us"]<=b["start_us"] for a,b in zip(worker.jobs,worker.jobs[1:]))
        assert all(r["source_upper_us"]<r["origin_us"] for r in env.g.snapshots
                   if r["component"] in {"dqi","occupancy"})
        summary=env.summary(start_us=200000)
        summary.update(case_id=cid,n=n,m=m,regime=regime,seed=600123,mac_mode=mode,stack_delay_us=stack,
            ideal=ideal,diagnostic_server_budgets_us=budgets,protocol_hash=value["protocol_hash"],
            physics_sha256=physics_hash.hexdigest(),
            dqi_model_sha256=predictor.meta["weights_sha256"],occupancy_model_sha256=matched.meta["weights_sha256"],
            decision_to_access=quantiles(summary["mac"]["decision_to_access_us"]),
            request_to_access=quantiles(summary["mac"]["request_to_access_us"]),
            packet_arrival_to_completion=quantiles(summary["packets"]["completion_latencies_us"]),
            packet_arrival_to_first_tx=quantiles(summary["packets"]["first_tx_latencies_us"]))
        if duration>=1000 and not ideal:
            assert not env.grants and not env.mac.attempts and summary["cpu_busy_slots"]>0
        output=root/"w4_cases"/cid
        for name,data in {"summary":summary,"decisions":env.decisions,"grants":env.grants,"slot_outcomes":env.slots,
            "packets":env.packets.records,"service_pieces":env.packets.pieces,"mac_cycles":env.mac.cycles,
            "mac_attempts":env.mac.attempts,"backoff_slots":env.mac.backoffs,"event_ledger":env.clock.ledger,
            "control_messages":env.g.link.records,"guidance_receipts":env.g.receipts,"server_snapshots":env.g.snapshots}.items():
            protocol.write_json(output/f"{name}.json",data,root)
        protocol.write_json(output/"worker_jobs.json",{w.name:w.jobs for w in [env.g.server,*env.g.vt]},root)
        results.append(summary)
        print(f"W4 {cid}: grants={len(env.grants)} attempts={len(env.mac.attempts)} goodput={summary['packets']['window_goodput_mbps']:.4f} Mbps",flush=True)
        del env,g,predictor,stream
        gc.collect()
    paired=[r for r in results if r["n"]==30 and r["m"]==30 and not r["ideal"]]
    assert len(paired)==6 and len({r["dqi_model_sha256"] for r in paired})==1
    assert len({r["physics_sha256"] for r in paired})==1
    assert all(protocol.file_hash(protocol.ROOT/path)==digest for path,digest in guarded.items())
    protocol.verify_protected(value["protected_hashes"])
    report=dict(level="W4_only",w4_checks_passed=True,preflight_passed=False,research_evidence=False,
        protocol_hash=value["protocol_hash"],read_only_parent_files_verified=len(guarded),
        cases=results,limitations=["diagnostic selector is not trained RL",
        "fixed diagnostic durations are not measured deployment costs", "320 slots do not establish stable scalability/performance",
        "in-memory complete diagnostic ledgers require streaming/bounding before formal long runs",
        "W5 learner, W6 profiling and W7 scientific preflight remain pending"])
    protocol.write_json(root/"w4_validation.json",report,root)
    return report
