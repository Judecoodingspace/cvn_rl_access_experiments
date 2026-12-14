"""Matched Attention-LSTM trainer and strict frozen loader; lazy Torch imports."""
from __future__ import annotations

import json
import time
import numpy as np
from .protocol import SOURCE_FAMILY,FEATURES,RECIPE,digest,file_hash,read_json,write_json
from .data import load_prepared


def _architecture(recipe):
    from cvn_rl.predictors.attention_lstm import AttentionLSTMDQIPredictor
    return AttentionLSTMDQIPredictor(input_size=40,output_size=10,hidden_size=recipe["hidden_size"],
        num_layers=recipe["num_layers"],attention_size=recipe["attention_size"],dropout=recipe["dropout"])


def parameter_hash(model):
    import hashlib
    h=hashlib.sha256()
    for name,tensor in sorted(model.state_dict().items()):
        a=tensor.detach().cpu().numpy()
        h.update(name.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()


def validate_scaler(scaler):
    if scaler.get("features")!=FEATURES or scaler.get("flatten_order")!="channel_then_feature":
        raise ValueError("wrong feature schema")
    if scaler.get("hash")!=digest({k:v for k,v in scaler.items() if k!="hash"}):
        raise ValueError("scaler identity changed")
    mean=np.asarray(scaler["mean"],np.float32); std=np.asarray(scaler["std"],np.float32)
    if mean.shape!=(40,) or std.shape!=(40,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std<=0):
        raise ValueError("invalid fitted scaler")
    return mean,std


def train_predictor(ctx,device="auto",smoke_epochs=None,resume=False,progress=None):
    import torch
    from torch.utils.data import Dataset,DataLoader
    root,prepared=load_prepared(ctx)
    recipe=ctx["config"]["recipe"]
    if smoke_epochs is not None and ctx["config"]["research_evidence"]:
        raise ValueError("cannot shorten a research predictor task")
    epochs=recipe["epochs"] if smoke_epochs is None else int(smoke_epochs)
    if epochs<1: raise ValueError("positive epochs required")
    output=ctx["root"]/"models/T00"; marker=output/"model_meta.json";task=output/"training_task.json"
    task_spec={"signature":ctx["predictor_signature"],"prepared_hash":file_hash(root/"prepared.json"),
               "target":prepared["target"],"recipe":recipe,"epoch_budget":epochs,
               "research_evidence":ctx["config"]["research_evidence"]}
    task_signature=digest(task_spec)
    if marker.exists():
        previous=read_json(marker)
        if not resume:raise FileExistsError("completed predictor exists; use --resume")
        if previous.get("task_signature")!=task_signature or previous.get("identity_hash")!=digest({k:v for k,v in previous.items() if k!="identity_hash"}) or file_hash(output/"predictor.pt")!=previous["weights_hash"]:
            raise ValueError("completed predictor identity/hash differs")
        return previous
    if output.exists() and any(output.iterdir()):
        if not task.is_file() or read_json(task).get("task_signature")!=task_signature:
            raise ValueError("incomplete predictor has unverified/different inputs")
    output.mkdir(parents=True,exist_ok=True)
    write_json(task,{"task_signature":task_signature,"spec":task_spec,"status":"running",
                     "restart_semantics":"restart training from epoch1; no optimizer continuation"})
    mean,std=validate_scaler(prepared["scaler"])
    reference=prepared["reference_mbps"]
    if not np.isfinite(reference) or reference<=0: raise ValueError("invalid label reference")
    torch.set_num_threads(4); torch.manual_seed(recipe["seed"])
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(recipe["seed"])
    dev=torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device=="auto" else device)

    class Windows(Dataset):
        def __init__(self,split):
            self.arrays=[]; self.items=[]
            for row in prepared["entries"]:
                if row["split"]!=split: continue
                f=np.load(root/row["features"],mmap_mode="r")
                a=np.load(root/row["anchors"]); z=np.load(root/row["z"],mmap_mode="r")
                i=len(self.arrays);self.arrays.append((f,a,z))
                self.items.extend((i,j) for j in range(len(a)))
        def __len__(self): return len(self.items)
        def __getitem__(self,i):
            b,j=self.items[i];f,a,z=self.arrays[b];anchor=int(a[j])
            x=(np.asarray(f[anchor-199:anchor+1],np.float32)-mean)/std
            if x.shape!=(200,40): raise ValueError("bad causal input window")
            return torch.from_numpy(x.copy()),torch.from_numpy(np.clip(z[j]/reference,0,1).astype(np.float32))

    loaders={split:DataLoader(Windows(split),batch_size=recipe["batch_size"],shuffle=split=="train",num_workers=0)
             for split in ("train","val","test")}
    if any(not len(loader.dataset) for loader in loaders.values()): raise ValueError("empty split")
    model=_architecture(recipe).to(dev)
    optimizer=torch.optim.Adam(model.parameters(),lr=recipe["learning_rate"],weight_decay=recipe["weight_decay"])
    def evaluate(loader):
        model.eval(); total=0.; n=0
        with torch.no_grad():
            for x,y in loader:
                p=model(x.to(dev));loss=torch.nn.functional.mse_loss(p,y.to(dev),reduction="sum")
                total+=float(loss.item());n+=y.numel()
        return total/n
    best=float("inf");best_state=None;best_epoch=0;stale=0;history=[];started=time.perf_counter();updates=0
    initial_parameter_hash=parameter_hash(model)
    for epoch in range(1,epochs+1):
        model.train();total=0.;n=0
        for x,y in loaders["train"]:
            x,y=x.to(dev),y.to(dev);optimizer.zero_grad(set_to_none=True)
            p=model(x);loss=torch.nn.functional.mse_loss(p,y)
            if not torch.isfinite(loss): raise ValueError("nonfinite model loss")
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),recipe["gradient_clip"])
            if not torch.isfinite(norm): raise ValueError("nonfinite model gradient")
            optimizer.step();updates+=1;total+=float(loss.item())*y.numel();n+=y.numel()
            if progress and updates%25==0:progress.update(current=f"train epoch {epoch}",epoch=epoch,epoch_budget=epochs,
                optimizer_updates=updates,samples_completed=n//10,samples_total=len(loaders["train"].dataset),
                completed=epoch-1,total=epochs)
        val=evaluate(loaders["val"])
        row={"epoch":epoch,"train_mse":total/n,"val_mse":val};history.append(row)
        if progress:progress.update(current="validation",epoch=epoch,completed=epoch,total=epochs,train_mse=total/n,val_mse=val)
        print(json.dumps(row),flush=True);write_json(output/"history.json",history)
        if val<best:
            best=val;best_epoch=epoch;stale=0;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else: stale+=1
        if stale>=recipe["patience"]: break
    if best_state is None: raise ValueError("no valid validation checkpoint")
    model.load_state_dict(best_state);model.eval()
    metrics={s:evaluate(loaders[s]) for s in ("train","val","test")}
    weights=output/"predictor.pt";temp=output/"predictor.partial.pt"
    torch.save(best_state,temp);temp.replace(weights)
    meta={"source_family":SOURCE_FAMILY,"input_size":40,"output_size":10,"history_slots":200,
          "label_vehicles":15,"features":FEATURES,"target":prepared["target"],"scaler":prepared["scaler"],
          "reference_mbps":reference,"prepared_hash":file_hash(root/"prepared.json"),"signature":ctx["predictor_signature"],
          "identity_kind":"predictor_dependency_identity_v1","execution_signature_at_creation":ctx["signature"],
          "task_signature":task_signature,
          "research_evidence":ctx["config"]["research_evidence"],"recipe":recipe,"epochs_executed":len(history),
          "epoch_budget":epochs,"best_epoch":best_epoch,"val_mse":best,"metrics":metrics,
          "weights_hash":file_hash(weights),"parameter_hash":parameter_hash(model),"device":str(dev),
          "parameter_count":sum(p.numel() for p in model.parameters()),"optimizer_updates":updates,
          "initial_parameter_hash":initial_parameter_hash,
          "wall_seconds":time.perf_counter()-started,"model_selection":"validation_mse_only"}
    meta["identity_hash"]=digest(meta);write_json(marker,meta)
    write_json(task,{"task_signature":task_signature,"spec":task_spec,"status":"completed",
                     "meta_hash":file_hash(marker),"weights_hash":file_hash(weights)})
    return meta


class FrozenDQI:
    def __init__(self,model_dir,expected_target,expected_scaler_hash=None,expected_signature=None,
                 expected_prepared_hash=None,allow_smoke=False,device="cpu",expected_reference_mbps=None):
        import torch
        from pathlib import Path
        folder=Path(model_dir);meta=read_json(folder/"model_meta.json")
        if meta.get("identity_hash")!=digest({k:v for k,v in meta.items() if k!="identity_hash"}):
            raise ValueError("model metadata identity changed")
        if meta["source_family"]!=SOURCE_FAMILY or meta["input_size"]!=40 or meta["output_size"]!=10 or meta["history_slots"]!=200 or meta["label_vehicles"]!=15:
            raise ValueError("wrong model source/schema/time/collection")
        if meta["target"]!=expected_target: raise ValueError("model target mismatch")
        if meta["features"]!=FEATURES or meta["recipe"]!=RECIPE: raise ValueError("model feature/recipe mismatch")
        reference=meta.get("reference_mbps")
        if not isinstance(reference,(int,float)) or not np.isfinite(reference) or reference<=0:
            raise ValueError("invalid model reference")
        if expected_reference_mbps is not None and reference!=expected_reference_mbps:
            raise ValueError("model reference mismatch")
        if not meta["research_evidence"] and not allow_smoke: raise ValueError("smoke model is not a formal predictor")
        if expected_scaler_hash and meta["scaler"]["hash"]!=expected_scaler_hash: raise ValueError("scaler mismatch")
        if expected_signature and meta["signature"]!=expected_signature: raise ValueError("protocol mismatch")
        if expected_prepared_hash and meta["prepared_hash"]!=expected_prepared_hash: raise ValueError("prepared data mismatch")
        if file_hash(folder/"predictor.pt")!=meta["weights_hash"]: raise ValueError("model weights changed")
        self.mean,self.std=validate_scaler(meta["scaler"])
        self.device=torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device=="auto" else device)
        self.model=_architecture(meta["recipe"]).to(self.device)
        self.model.load_state_dict(torch.load(folder/"predictor.pt",map_location=self.device,weights_only=True))
        self.model.eval()
        for p in self.model.parameters():p.requires_grad_(False)
        if parameter_hash(self.model)!=meta["parameter_hash"]:raise ValueError("loaded weights differ")
        self.identity=meta

    def predict_windows(self,features,updates,batch_size=128):
        import torch
        f=np.asarray(features,np.float32);u=np.asarray(updates,int)
        if f.ndim!=2 or f.shape[1]!=40 or not np.isfinite(f).all() or u.ndim!=1 or np.any(u<200) or np.any(u>len(f)):
            raise ValueError("invalid causal inference windows")
        before=parameter_hash(self.model);outputs=[]
        with torch.no_grad():
            for start in range(0,len(u),batch_size):
                times=u[start:start+batch_size]
                x=np.stack([(f[t-200:t]-self.mean)/self.std for t in times])
                y=self.model(torch.from_numpy(x).to(self.device)).cpu().numpy()
                outputs.append(y)
        if parameter_hash(self.model)!=before:raise AssertionError("inference changed weights")
        return np.concatenate(outputs) if outputs else np.empty((0,10),np.float32)
