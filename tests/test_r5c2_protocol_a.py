from __future__ import annotations
import copy
from pathlib import Path
import sys
import uuid
import numpy as np
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from cvn_rl.experiments.r5c2_controlled.protocol import SOURCE_FAMILY,FEATURES,legacy_config,target_spec,resolve,digest,write_json,file_hash,read_json
from cvn_rl.experiments.r5c2_controlled.data import generate_raw,raw_features,labels,fit_preprocessing,prepare_labels
from cvn_rl.experiments.r5c2_controlled.guidance import freshness,cache_dqi,non_dqi_arrays
from cvn_rl.experiments.r5c2_controlled.environment import ProtocolAEnv
from cvn_rl.simulation.multi_traces import generate_multi_vehicle_trace
from cvn_rl.simulation.state_builder import feature_slices
from cvn_rl.simulation.dqi_labels import latency_constrained_goodput

class TestPredictor:
    __test__=False
    identity={"source_family":SOURCE_FAMILY,"weights_hash":"test-only","target":target_spec(),"research_evidence":False}
    def predict_windows(self,f,updates):
        rows=[]
        for t in updates:
            x=f[t-200:t]
            assert x.shape==(200,40)
            rows.append(np.clip(.5+np.arange(10)*.01+x[:,0].mean()/1000,0,1))
        return np.asarray(rows).reshape(-1,10)

@pytest.fixture
def raw():
    return generate_raw(915002,420,10,"unit_A")

@pytest.fixture
def workspace_tmp():
    p=ROOT/"tmp"/("A_unit_"+uuid.uuid4().hex)
    p.mkdir(parents=True)
    return p

def test_old_core_and_supervision_tail_are_separate(raw):
    reference=generate_multi_vehicle_trace(legacy_config(),915002,420,"unit_A")
    for k,v in vars(reference).items():
        if isinstance(v,np.ndarray):np.testing.assert_array_equal(v,getattr(raw.core,k),err_msg=k)
    np.testing.assert_array_equal(raw.rates[:420],reference.quality_mbps)
    assert raw.rates.shape==(620,10,10)
    assert raw.core.quality_lookahead_mbps.shape[0]==0
    before=raw_features(raw.core).copy()
    raw.rates[420:]=1e6
    np.testing.assert_array_equal(before,raw_features(raw.core))

def test_vehicle_time_quantiles_and_window_endpoints():
    t=np.arange(440)[:,None,None];v=np.array([2.,11.,41.])[None,:,None]
    rates=v+(t%7)*3.;anchors=np.array([199,209])
    target=target_spec(horizon=50)
    z=labels(rates,anchors,target)
    g=latency_constrained_goodput(rates,delay_max_ms=5,delay_beta_ms=2)
    expected=np.stack([np.quantile(np.quantile(g[a+1:a+51],.1,axis=1),.1,axis=0) for a in anchors])
    np.testing.assert_allclose(z,expected)
    assert not np.allclose(z,labels(rates,anchors,target_spec(qv=.8,horizon=50)))
    assert not np.allclose(z,labels(rates,anchors,target_spec(qt=.8,horizon=50)))
    altered=rates.copy();altered[250]=1000.
    np.testing.assert_array_equal(labels(altered,anchors[:1],target),z[:1])
    with pytest.raises(ValueError):labels(rates,np.array([198]),target)

def test_training_only_reference_and_scaler():
    rng=np.random.default_rng(3);train=[rng.normal(size=(250,40)),rng.normal(size=(260,40))]
    z=[rng.uniform(1,9,(20,10))]
    scaler,reference=fit_preprocessing(train,z)
    validation=rng.normal(size=(300,40));validation[:]=1e9
    test=rng.uniform(size=(10,10));test[:]=1e12
    again,r2=fit_preprocessing(train,z)
    assert scaler==again and reference==r2
    assert reference==pytest.approx(np.quantile(z[0],.95))
    assert scaler["train_rows"]==510 and scaler["features"]==FEATURES

@pytest.mark.parametrize("rule",["exp","linear","off"])
def test_freshness_boundaries(rule):
    f,v,w,expired=freshness([.8,.8,.8],[0,100,101],[0,0,0],rule=rule)
    np.testing.assert_allclose(v,[100]*3)
    np.testing.assert_allclose(f,[.8]*3 if rule=="off" else [.8,.8/np.e,0])
    np.testing.assert_array_equal(expired,[False]*3 if rule=="off" else [False,False,True])

def test_cache_is_causal_and_holds_received_cci(raw):
    trace,audit=cache_dqi(raw.core,TestPredictor(),period=50)
    assert audit["updates"]==[200,250,300,350,400]
    np.testing.assert_array_equal(trace.dqi_input_cutoff_slot[200:250],np.full(50,199))
    np.testing.assert_array_equal(trace.dqi_age[200:250,0],np.arange(50))
    np.testing.assert_array_equal(trace.dqi_validity_slots[201:250],np.repeat(trace.dqi_validity_slots[200:201],49,0))
    np.testing.assert_array_equal(trace.fresh_dqi[:200],np.full((200,10),.5))
    changed=copy.deepcopy(raw.core);changed.snr_db[300:]+=50;changed.rss_dbm[300:]+=50;changed.cci[300:]=0.
    alternative,_=cache_dqi(changed,TestPredictor(),period=50)
    np.testing.assert_array_equal(trace.fresh_dqi[:301],alternative.fresh_dqi[:301])
    assert not np.array_equal(trace.fresh_dqi[350:],alternative.fresh_dqi[350:])
    for k,v in non_dqi_arrays(raw.core).items():
        np.testing.assert_array_equal(v,getattr(trace,k),err_msg=k)

def test_wrong_source_and_future_exposure_rejected(raw):
    wrong=TestPredictor();wrong.identity={**wrong.identity,"source_family":"UMi"}
    with pytest.raises(ValueError,match="source"):cache_dqi(raw.core,wrong)
    from dataclasses import replace
    leaked=replace(raw.core,quality_lookahead_mbps=raw.rates[420:])
    with pytest.raises(ValueError):cache_dqi(leaked,TestPredictor())
    with pytest.raises(ValueError):ProtocolAEnv(leaked)
    wrong_core=replace(raw.core,dqi_metadata={"protocol_A_raw_source":"UMi"})
    with pytest.raises(ValueError,match="source"):cache_dqi(wrong_core,TestPredictor())
    with pytest.raises(ValueError,match="source"):ProtocolAEnv(wrong_core)

def test_actual_dqi_cache_keeps_legacy_mask_and_physics(raw):
    trace,_=cache_dqi(raw.core,TestPredictor())
    full=ProtocolAEnv(trace,"F");neutral=ProtocolAEnv(trace,"P")
    x,_=full.reset();y,_=neutral.reset();assert x.shape==y.shape==(10,66)
    fields=feature_slices(10,full.state_features)
    keep=np.ones(66,bool)
    for k in ("fresh_dqi","dqi_age","dqi_available"):keep[fields[k]]=False
    for t in range(240):
        masks=[np.stack([i["action_mask"] for i in e.agent_infos()]) for e in (full,neutral)]
        np.testing.assert_array_equal(masks[0],masks[1]);np.testing.assert_array_equal(x[:,keep],y[:,keep])
        np.testing.assert_array_equal(y[:,fields["dqi_age"]],np.zeros((10,10)))
        actions=np.array([a[(t+v)%len(a)] for v in range(10) for a in [np.flatnonzero(masks[0][v])]])
        x,r,_,a=full.step(actions);y,s,_,b=neutral.step(actions)
        np.testing.assert_array_equal(r,s)
        for k in ("served_bits","actual_interference_mw","queue_lengths","packet_generated","packet_dropped","packet_completed","pu_violation_per_channel"):
            np.testing.assert_array_equal(a[k],b[k],err_msg=k)
    assert full.config["underlay_rate_model"]=="legacy_v1"
    assert np.any(x[:,fields["fresh_dqi"]]!=y[:,fields["fresh_dqi"]])
    bad=legacy_config();bad["underlay_rate_model"]="power_aware_v1"
    with pytest.raises(ValueError):ProtocolAEnv(trace,config=bad)
    reordered=legacy_config();reordered["state_features"][0:2]=reordered["state_features"][1::-1]
    with pytest.raises(ValueError,match="observation"):ProtocolAEnv(trace,config=reordered)

def test_prepare_smoke_scope_and_guard(workspace_tmp):
    ctx=resolve(overrides={"research_evidence":False,"output_root":str(workspace_tmp),"label_slots":260,
        "split_seeds":{"train":[991101],"val":[992101],"test":[993101]}})
    p=prepare_labels(ctx);assert p["label_vehicles"]==15 and not p["research_evidence"]
    assert p["scaler"]["train_rows"]==260 and len(p["entries"])==3
    assert p["target"]==target_spec()
    assert prepare_labels(ctx,resume=True)==p
    marker=ctx["root"]/"data/labels/prepared.json"
    altered=copy.deepcopy(p);altered["reference_mbps"]*=2;write_json(marker,altered)
    with pytest.raises(ValueError,match="manifest"):prepare_labels(ctx,resume=True)
    write_json(marker,p)
    feature=ctx["root"]/"data/labels"/p["entries"][0]["features"]
    a=np.load(feature);a[0,0]+=1.;np.save(feature,a)
    with pytest.raises(ValueError,match="changed"):prepare_labels(ctx,resume=True)

def test_strict_model_identity_and_causal_roundtrip(workspace_tmp):
    import torch
    from cvn_rl.experiments.r5c2_controlled.models import _architecture,parameter_hash,FrozenDQI
    torch.set_num_threads(2);torch.manual_seed(12)
    ctx=resolve(overrides={"research_evidence":False,"output_root":str(workspace_tmp)})
    scaler,_=fit_preprocessing([np.zeros((200,40))],[np.ones((2,10))])
    model=_architecture(ctx["config"]["recipe"]);folder=workspace_tmp/"model";folder.mkdir()
    torch.save(model.state_dict(),folder/"predictor.pt")
    meta={"source_family":SOURCE_FAMILY,"input_size":40,"output_size":10,"history_slots":200,
        "label_vehicles":15,"research_evidence":False,"features":FEATURES,"target":target_spec(),
        "scaler":scaler,"recipe":ctx["config"]["recipe"],"reference_mbps":1.,"weights_hash":file_hash(folder/"predictor.pt"),
        "parameter_hash":parameter_hash(model),"signature":ctx["predictor_signature"],"prepared_hash":"test-only"}
    meta["identity_hash"]=digest(meta);write_json(folder/"model_meta.json",meta)
    with pytest.raises(ValueError,match="smoke"):FrozenDQI(folder,target_spec())
    with pytest.raises(ValueError,match="target"):FrozenDQI(folder,target_spec(horizon=50),allow_smoke=True)
    with pytest.raises(ValueError,match="reference"):FrozenDQI(folder,target_spec(),allow_smoke=True,expected_reference_mbps=2.)
    frozen=FrozenDQI(folder,target_spec(),allow_smoke=True)
    f=np.zeros((220,40),np.float32);first=frozen.predict_windows(f,[200]);f[200:]=1000
    np.testing.assert_array_equal(first,frozen.predict_windows(f,[200]))
    assert first.shape==(1,10) and np.isfinite(first).all()
    assert parameter_hash(frozen.model)==meta["parameter_hash"]
    with pytest.raises(ValueError):frozen.predict_windows(f,[199])
    wrong=copy.deepcopy(meta);wrong["source_family"]="UMi";wrong["identity_hash"]=digest({k:v for k,v in wrong.items() if k!="identity_hash"})
    write_json(folder/"model_meta.json",wrong)
    with pytest.raises(ValueError,match="source"):FrozenDQI(folder,target_spec(),allow_smoke=True)


def test_predictor_dependency_identity_is_separate_from_execution(workspace_tmp):
    from cvn_rl.experiments.r5c2_controlled.protocol import predictor_identity
    ctx=resolve(overrides={"research_evidence":False,"output_root":str(workspace_tmp)})
    sources=copy.deepcopy(ctx["sources"])
    for p in sources:
        if p.endswith(("implementation_plan.md","test_r5c2_protocol_a.py","pool.py","r5c2_dqi_snr_ar_A_v1.py")):
            sources[p]="unrelated-execution-change"
    cfg=copy.deepcopy(ctx["config"]);cfg["output_root"]="tmp/different_output";cfg["rl_budget"]["train_slots"]=1000
    assert digest(predictor_identity(cfg,ctx["background"],sources))==ctx["predictor_signature"]
    for p in sources:
        if p.endswith("r5c2_controlled/data.py"):sources[p]="changed-label-implementation"
    assert digest(predictor_identity(cfg,ctx["background"],sources))!=ctx["predictor_signature"]


def test_nominal_task_pool_and_budgets():
    from cvn_rl.experiments.r5c2_controlled.protocol import RL_BUDGET,pool_tasks
    rows=pool_tasks(RL_BUDGET)
    assert len(rows)==80 and len({r["id"] for r in rows})==80
    assert len({r["seed"] for r in rows})==80
    assert sum(r["slots"] for r in rows)==325000
    assert sum(r["kind"]=="train" for r in rows)==5
    assert sum(r["kind"]=="validation" for r in rows)==50
    assert sum(r["kind"]=="final" for r in rows)==25
    assert rows[1]["seed"]==1000003+10007 and rows[11]["seed"]==2000033+20011
    assert 10*(30000//1000)*10==3000 and 10*5==50
    with pytest.raises(ValueError,match="formal RL budget"):
        resolve(overrides={"rl_budget":{**RL_BUDGET,"train_slots":1000}})


def _small_pool_context(workspace_tmp):
    return resolve(overrides={"research_evidence":False,"output_root":str(workspace_tmp),"label_slots":260,
        "split_seeds":{"train":[991101],"val":[992101],"test":[993101]},
        "rl_budget":{"policy_seeds":[1],"train_slots":260,"checkpoint_every":260,"validation_episodes":1,
                     "validation_slots":260,"final_episodes":1,"final_slots":260}})


def _pool_predictor():
    predictor=TestPredictor();predictor.identity={**predictor.identity,"val_mse":.1,"parameter_count":0}
    predictor.identity["identity_hash"]=digest(predictor.identity)
    return predictor


def test_pool_roundtrip_resume_and_tamper_rejection(workspace_tmp,monkeypatch):
    from cvn_rl.experiments.r5c2_controlled import pool
    ctx=_small_pool_context(workspace_tmp);predictor=_pool_predictor()
    monkeypatch.setattr(pool,"load_predictor",lambda *_:predictor)
    p=pool.prepare_pool(ctx)
    assert p["unique_cores"]==3 and p["expected_final_episodes"]==2
    assert p["expected_checkpoint_validation_episodes"]==2 and p["shared_by_groups"]==["F","P"]
    assert pool.prepare_pool(ctx,resume=True)==p
    loaded=pool.load_pool(ctx,predictor.identity,verify_all=True)
    trace,audit,row=pool.load_core(ctx,"train_p1",pool=loaded)
    raw,tail,_=pool.load_core(ctx,"train_p1",guided=False,pool=loaded)
    np.testing.assert_array_equal(raw.quality_mbps,trace.quality_mbps)
    assert tail.shape==(200,10,10) and trace.quality_lookahead_mbps.size==0
    assert ProtocolAEnv(trace).reset()[0].shape==(10,66)
    path=ctx["root"]/"data/rl_pool/train_p1/quality_tail.npy"
    a=np.load(path);a[0,0,0]+=1;np.save(path,a)
    with pytest.raises(ValueError,match="changed"):pool.load_core(ctx,"train_p1",pool=loaded)
    with pytest.raises(ValueError,match="changed"):pool.prepare_pool(ctx,resume=True)


def test_transfer_and_input_preflight_never_use_final_for_adaptation(workspace_tmp,monkeypatch):
    from cvn_rl.experiments.r5c2_controlled import pool,diagnostics,preflight
    ctx=_small_pool_context(workspace_tmp);predictor=_pool_predictor()
    monkeypatch.setattr(pool,"load_predictor",lambda *_:predictor)
    monkeypatch.setattr(diagnostics,"load_predictor",lambda *_:predictor)
    monkeypatch.setattr(preflight,"load_predictor",lambda *_:predictor)
    prepare_labels(ctx);pool.prepare_pool(ctx)
    visited=[];original=diagnostics.load_core
    def guarded(*a,**k):
        visited.append(a[1]);assert not a[1].startswith("final_")
        return original(*a,**k)
    monkeypatch.setattr(diagnostics,"load_core",guarded)
    diag=diagnostics.transfer_diagnostics(ctx)
    assert visited==["validation_p1_e00"] and not diag["RL_final_pool_accessed"]
    assert len(diag["rows"])==3
    write_json(ctx["root"]/"interface_validation.json",{"execution_signature":ctx["signature"],"passed":True})
    gate=preflight.nominal_preflight(ctx)
    assert gate["passed"] and not gate["scientific_freeze"] and gate["new_RL_training"]==0
    assert len(gate["pool_cores_checked"])==3
    assert all(r["old_arrays_exactly_equal"]==28 for r in gate["representative_prefix_checks"])
    assert all(r["replay"]["packet_bit_book"] for r in gate["representative_prefix_checks"])


def test_rank_diagnostics_ties_and_undefined_rows():
    from cvn_rl.experiments.r5c2_controlled.diagnostics import prediction_metrics
    p=np.array([[1,2,3],[1,1,1],[2,1,1]],float);y=np.array([[1,2,3],[2,2,2],[2,1,1]],float)
    m=prediction_metrics(p,y)
    assert m["mean_within_window_spearman"]==pytest.approx(1)
    assert m["undefined_spearman_windows"]==1 and m["truth_top1_tie_windows"]==1
    assert m["top1_hits_any_tied_truth_max_fraction"]==1

