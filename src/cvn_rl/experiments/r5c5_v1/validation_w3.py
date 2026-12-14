"""Real-model Markov comparison and finite control-chain diagnostic cases."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from . import protocol
from .data import _inside
from .training import load_dataset
from .predictors import FrozenDQI, FrozenOccupancy
from .matched_occupancy import MatchedOccupancy, idle_trace
from .physics_stream import physical_entry, StreamingPhysics
from .guidance import GuidanceEngine
from .messages import encode


def load_dqi(source_root, entry, m, device):
    source = _inside(Path(source_root).resolve(), Path(source_root).resolve())
    old = protocol.read_json(source / "resolved_protocol.json")
    protocol.verify_protected(old["protected_hashes"])
    index = protocol.read_json(source / "models/pilot/model_index.json")
    item = index["models"][f"stress_M{m:02}"]
    folder = _inside(source / item["attempt"], source)
    if protocol.file_hash(folder / "model_meta.json") != item["meta_sha256"]:
        raise ValueError("read-only DQI parent index/hash mismatch")
    meta = protocol.read_json(folder / "model_meta.json")
    dataset = (protocol.ROOT / meta["source_dataset"]).resolve()
    candidates = [p for p in dataset.parents if p.parent == (protocol.ROOT / "tmp").resolve()
                  and p.name.startswith("r5c5_preflight_v1")]
    if len(candidates) != 1:
        raise ValueError("pilot DQI dataset outside isolated namespace")
    base, manifest, pre, prepared_hash = load_dataset(candidates[0], entry, m, "stress")
    if base != dataset or prepared_hash != meta["prepared_manifest_sha256"]:
        raise ValueError("pilot DQI dataset provenance mismatch")
    return FrozenDQI(folder, entry, m, manifest["data_spec_hash"], pre["hash"],
                     input_branch="stress", device=device, allow_pilot=True)


def quantiles(values):
    if not values:
        return {"samples": 0, "p50_us": None, "p95_us": None, "mean_us": None}
    return {"samples": len(values), "p50_us": float(np.quantile(values,.5)),
            "p95_us": float(np.quantile(values,.95)), "mean_us": float(np.mean(values))}


def periodic_bits(entry, n, m):
    zero = np.zeros(m,np.float32)
    kinds = {"telemetry": dict(snr=zero,rss=zero,doppler=zero,valid=np.ones(m,bool)),
             "cam": dict(position=np.zeros(3)), "dqi": dict(raw=zero,rho=zero),
             "theta": dict(theta=zero), "cap": dict(cap=zero)}
    sizes={kind:encode(kind,1,0,0,m,**fields).bits for kind,fields in kinds.items()}
    return sum(sizes[kind] * (n if kind in {"telemetry","cam","cap"} else 1) *
               (10 if kind=="cam" else 100) for kind in kinds)


def check_occupancy(value):
    root=protocol.output_root(value["entry"])
    completed=protocol.read_json(root/"models/pilot/occupancy_markov/completed.json")
    folder=root/"models/pilot/occupancy_markov"/completed["attempt"]
    if protocol.file_hash(folder/"training_manifest.json")!=completed["manifest_sha256"]:
        raise ValueError("matched occupancy completion changed")
    from .data import _validate_manifest
    _validate_manifest(folder,protocol.read_json(folder/"training_manifest.json"))
    matched=MatchedOccupancy(folder,value["entry"],device=value["devices"]["server"],allow_pilot=True)
    old=FrozenOccupancy(value["entry"],device=value["devices"]["server"])
    rows=[]
    for regime in value["entry"]["occupancy_training"]["regimes"]:
        parameters=value["entry"]["regimes"][regime]
        for m in protocol.MODEL_CHANNELS:
            idle=idle_trace(value["entry"],regime,43001,513,m)
            p,q,y,previous=[],[],[],[]
            for origin in range(50,512,10):
                kwargs=dict(forecast_origin_slot=origin,source_upper_slot=origin-1)
                p.append(matched.predict(idle[origin-50:origin],**kwargs))
                q.append(old.predict(idle[origin-50:origin],**kwargs))
                y.append(idle[origin]);previous.append(idle[origin-1])
            p,q,y,previous=map(np.stack,(p,q,y,previous))
            conditional=np.where(previous==1,1-parameters["p01"],parameters["p10"])
            rows.append(dict(regime=regime,channels=m,windows=len(y),cells=y.size,
                matched_brier=float(np.mean((p-y)**2)),legacy_brier=float(np.mean((q-y)**2)),
                matched_accuracy=float(np.mean((p>=.5)==(y>=.5))),legacy_accuracy=float(np.mean((q>=.5)==(y>=.5))),
                constant_half_brier=.25,persistence_accuracy=float(np.mean(previous==y)),
                known_transition_brier=float(np.mean((conditional-y)**2))))
    protocol.write_csv(root/"occupancy_domain_comparison.csv",rows,root)
    protocol.write_json(root/"occupancy_domain_validation.json",dict(level="matched_occupancy_pilot_only",
        implementation_checks_passed=True,preflight_passed=False,research_evidence=False,
        matched_meta_sha256=protocol.file_hash(folder/"model_meta.json"),rows=rows,
        note="Held-out seed43001; comparison does not select the validation-chosen model or change recipe."),root)
    return matched, rows


def check(value, *, dqi_root):
    if value["entry"]["execution_scope"]!="pilot":
        raise ValueError("W3 requires isolated pilot root")
    root=protocol.output_root(value["entry"])
    matched,comparison=check_occupancy(value)
    cases=[("ideal_n10m10",10,10,"competitive",0,True), ("finite_n10m10",10,10,"competitive",0,False)]
    cases += [(f"finite_n30m30_stack{stack}",30,30,"competitive",stack,False) for stack in value["entry"]["stack_delay_scan"]["values_us"]]
    cases += [("finite_n30m45_abundant",30,45,"abundant",0,False),("finite_n50m40",50,40,"competitive",0,False)]
    budgets={"aggregation":80,"cap":100,"dqi":300,"occupancy":150,"rx":30}
    results=[]
    for cid,n,m,regime,stack,ideal in cases:
        predictor=load_dqi(protocol.ROOT/dqi_root,value["entry"],m,value["devices"]["server"])
        stream=StreamingPhysics(physical_entry(value["entry"],m,regime),600123,320,n,"test",0,256)
        engine=None
        for chunk in stream:
            for i in range(chunk.slots):
                row={name:chunk.arrays[name][i] for name in ("position_m","velocity_m_s","occupancy","snr_db","rss_dbm","doppler_hz","report_mask")}
                if engine is None:
                    engine=GuidanceEngine(value["entry"],row["position_m"],row["velocity_m_s"],stream.pu,
                        predictor,matched,budgets,stack_delay_us=stack,ideal=ideal)
                engine.feed_completed(row,chunk.start_slot+i)
        started=[r for r in engine.link.records if "tx_start_us" in r]
        assert all(a["tx_end_us"]<=b["tx_start_us"] for a,b in zip(started,started[1:]))
        assert all(r["timestamp_us"]<=r["enqueue_us"]<=r["tx_start_us"]<=r["tx_end_us"]<=r["arrival_us"] for r in started)
        assert all(r["source_upper_us"]<r["origin_us"] for r in engine.snapshots if r["component"] in {"dqi","occupancy"})
        assert all(r["source_upper_us"]+1000==r["origin_us"] for r in engine.snapshots if r["component"]=="occupancy")
        for worker in [engine.server,*engine.vt]:
            assert all(a["finish_us"]<=b["start_us"] for a,b in zip(worker.jobs,worker.jobs[1:]))
        if not ideal:
            assert engine.link.summary()["transmitted_bits"] <= value["entry"]["control_link"]["rate_bps"]*.32
            assert all(r["stack_delay_us"]==stack for r in started)
        summary=engine.summary()
        dqi_inputs=[r for r in engine.snapshots if r["component"]=="dqi" and r["source_upper_us"]>=0]
        summary.update(case_id=cid,regime=regime,seed=600123,slots=320,protocol_hash=value["protocol_hash"],
            research_evidence=False,preflight_passed=False,diagnostic_budgets_us=budgets,
            dqi_model_sha256=predictor.meta["weights_sha256"],occupancy_model_sha256=matched.meta["weights_sha256"],
            tx_wait=quantiles([r["tx_wait_us"] for r in started]),
            received_guidance_age=quantiles([r["source_age_us"] for r in engine.receipts]),
            dqi_youngest_input_age=quantiles([r["origin_us"]-r["source_upper_us"] for r in dqi_inputs]),
            dqi_oldest_input_age=quantiles([r["origin_us"]-r["source_lower_us"] for r in dqi_inputs if r["source_lower_us"]>=0]),
            periodic_offered_bps=periodic_bits(value["entry"],n,m),
            periodic_demand_exceeds_capacity=periodic_bits(value["entry"],n,m)>value["entry"]["control_link"]["rate_bps"])
        output=root/"w3_cases"/cid
        protocol.write_json(output/"summary.json",summary,root)
        protocol.write_json(output/"control_messages.json",engine.link.records,root)
        protocol.write_json(output/"event_ledger.json",engine.clock.ledger,root)
        protocol.write_json(output/"server_snapshots.json",engine.snapshots,root)
        protocol.write_json(output/"guidance_receipts.json",engine.receipts,root)
        results.append(summary)
        print(f"W3 {cid}: messages={summary['control_link']['messages']} receipts={summary['guidance_receipts']} theta_expired={summary['theta_expired_receipts']}",flush=True)
    # Explicitly compare frozen-model same-scale stack points, never retimestamp targets.
    pair=[r for r in results if r["num_vehicles"]==30 and r["num_channels"]==30]
    assert len({r["dqi_model_sha256"] for r in pair})==1 and len({r["occupancy_model_sha256"] for r in pair})==1
    assert all(r["dqi_youngest_input_age"]["samples"]>0 for r in results)
    report=dict(level="W3_only",w3_checks_passed=True,preflight_passed=False,research_evidence=False,
        protocol_hash=value["protocol_hash"],cases=results,occupancy_comparison=comparison,
        limitations=["diagnostic budgets are not measured deployment costs","320-slot cases are not RL performance or stable long-run latency evidence",
                     "MAC/packet ledger/learner/profiling/scientific preflight remain pending"])
    protocol.write_json(root/"w3_validation.json",report,root)
    return report
