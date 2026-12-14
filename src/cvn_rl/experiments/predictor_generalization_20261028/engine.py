"""Train/validate first, seal all choices, and only then generate confirmation data."""
import json
import time
import platform
from pathlib import Path
import numpy as np
import torch
from .protocol import ROOT,CONFIG,cfg,read,write,sha,output,status,snapshot,verify_snapshot,own_sources,require_frozen
from . import data,models,metrics


def runtime():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    return dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__,
                device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
                torch_threads=2,training_backend='cuda' if torch.cuda.is_available() else 'cpu',
                cudnn_deterministic=True,cublas_workspace_config=':4096:8',float_dtype='float32')


def prepare():
    c=cfg(); root=output(); root.mkdir(parents=True,exist_ok=True)
    if (root/'study_frozen.json').exists():
        raise ValueError('training/validation access closed after selection seal')
    marker=root/'initial_identity.json'
    if marker.exists():
        initial=read(marker); verify_snapshot(initial['protected'])
        if initial['config_hash']!=sha(CONFIG):
            raise ValueError('configuration changed after data preparation')
    else:
        initial=dict(config_hash=sha(CONFIG),config=c,protected=snapshot(),runtime=runtime(),started_unix=time.time())
        write(marker,initial)
    sets=[set(c[k]) for k in ['train_environment_seeds','validation_environment_seeds','confirmation_environment_seeds']]
    if any(sets[i]&sets[j] for i in range(3) for j in range(i)):
        raise ValueError('split seed collision')
    known={941301,941302,941401,941402,941403,941404,941405,20260804,20260905,20261006,
           *range(1001,1021),*range(2001,2006),*range(3001,3006)}
    if set.union(*sets)&known:
        raise ValueError('known legacy/diagnostic seed reused')
    records=[]
    for task in ['dqi','occupancy']:
        for coverage in ['single','mixed']:
            for condition,seed in data.train_specs(task,coverage):
                path=data.save_trace(task,'train',condition,seed)
                records.append(dict(task=task,coverage=coverage,split='train',seed=seed,condition=condition,path=path.relative_to(root).as_posix()))
        for condition,seed in data.val_specs(task):
            path=data.save_trace(task,'validation',condition,seed)
            records.append(dict(task=task,split='validation',seed=seed,condition=condition,path=path.relative_to(root).as_posix()))
        status('prepared',task=task,records=len(records))
    files={str(p.relative_to(root)):sha(p) for p in (root/'data').rglob('*') if p.is_file()}
    write(root/'data_manifest.json',dict(config_hash=sha(CONFIG),records=records,files=files,
          confirmation_generated=False,split_unit='complete independent environment trajectory; paired conditions share a seed only within split'))
    distributions=[]
    for r in records:
        a=data.load_trace(root/r['path'])
        distributions.append(dict(task=r['task'],split=r['split'],coverage=r.get('coverage'),seed=r['seed'],
                                   condition=r['condition'],**metrics.label_distribution(a)))
    write(root/'diagnostics/train_validation_distributions.json',distributions)


def dataset(task,specs,split,pre=None):
    x,y=[],[]
    for condition,seed in specs:
        path=data.save_trace(task,split,condition,seed)
        a=data.load_trace(path)
        xx=data.windows(a['features'] if task=='dqi' else a['idle'],200 if task=='dqi' else 50)
        if task=='dqi':
            xx=models.transform(xx,pre)
        x.append(xx); y.append(a['y'] if task=='dqi' else a['y'].reshape(-1,1))
    return np.concatenate(x),np.concatenate(y)


def validation_loss(model,x,y,task,batch=512):
    model.eval(); total=torch.zeros((),device=x.device)
    with torch.no_grad():
        for i in range(0,len(x),batch):
            p=model(x[i:i+batch])
            if task=='dqi':
                total+=((p-y[i:i+batch])**2).sum()
            else:
                total+=torch.nn.functional.binary_cross_entropy(p,y[i:i+batch],reduction='sum')
    return float(total.cpu())/y.numel()


def train_all():
    c=cfg(); root=output(); runtime()
    if (root/'study_frozen.json').exists():
        raise ValueError('cannot train after confirmation seal')
    identity=read(root/'initial_identity.json'); verify_snapshot(identity['protected'])
    if not read(root/'preflight.json')['passed']:
        raise ValueError('real preflight is required before training')
    manifest=read(root/'data_manifest.json')
    for rel,h in manifest['files'].items():
        if sha(root/rel)!=h:
            raise ValueError('prepared input changed')
    device='cuda' if torch.cuda.is_available() else 'cpu'
    records=[]
    for task in ['dqi','occupancy']:
        families=c[task+'_candidates']
        for family in families:
            coverage=family.split('_')[0]
            specs=data.train_specs(task,coverage)
            folder=root/'models'/task/family
            pre=None
            if task=='dqi':
                features=[data.load_trace(data.save_trace(task,'train',cond,s))['features'] for cond,s in specs]
                pre=models.fit_scaler(features,family.endswith('bounded'))
                write(folder/'preprocessing.json',pre)
                del features
            x,y=dataset(task,specs,'train',pre)
            vx,vy=dataset(task,data.val_specs(task),'validation',pre)
            if not np.isfinite(x).all() or not np.isfinite(vx).all():
                raise ValueError('nonfinite normalized input')
            write(folder/'input_distribution.json',dict(train_abs_quantiles=np.quantile(np.abs(x),[.5,.95,.99,1]).tolist(),
                  validation_abs_quantiles=np.quantile(np.abs(vx),[.5,.95,.99,1]).tolist()))
            train_mean=y.mean(0).tolist()
            tx,ty=torch.as_tensor(x,device=device),torch.as_tensor(y,device=device)
            tvx,tvy=torch.as_tensor(vx,device=device),torch.as_tensor(vy,device=device)
            del x,y,vx,vy
            for seed in c['training_seeds']:
                dest=folder/f'seed_{seed}'; marker=dest/'metadata.json'
                if marker.exists():
                    meta=read(marker)
                    if meta['config_hash']!=sha(CONFIG) or meta['model_sha256']!=sha(dest/'model.pt') or meta['training_sources']!=own_sources():
                        raise ValueError('training resume identity mismatch')
                    records.append(meta); continue
                torch.manual_seed(seed); np.random.seed(seed)
                model=models.build(task,family).to(device)
                optimizer=torch.optim.Adam(model.parameters(),lr=c['learning_rate'],weight_decay=1e-5 if task=='dqi' else 0.)
                best=float('inf'); best_state=None; stale=0; logs=[]; started=time.perf_counter()
                for epoch in range(c['epochs'][task]):
                    model.train(); order=torch.randperm(len(tx),device=device)
                    total=torch.zeros((),device=device)
                    for i in range(0,len(tx),c['batch_size'][task]):
                        ix=order[i:i+c['batch_size'][task]]
                        optimizer.zero_grad(set_to_none=True)
                        p=model(tx[ix])
                        loss=((p-ty[ix])**2).mean() if task=='dqi' else torch.nn.functional.binary_cross_entropy(p,ty[ix])
                        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.); optimizer.step()
                        total+=loss.detach()*len(ix)
                    val=validation_loss(model,tvx,tvy,task)
                    entry=dict(epoch=epoch+1,train_loss=float(total.cpu())/len(tx),validation_loss=val,
                               elapsed_seconds=time.perf_counter()-started)
                    logs.append(entry)
                    if val<best-1e-7:
                        best=val; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                        best_epoch=epoch+1; stale=0
                    else:
                        stale+=1
                    status('training',task=task,family=family,training_seed=seed,**entry)
                    if stale>=c['patience']:
                        break
                if best_state is None:
                    raise ValueError('no finite validation checkpoint')
                dest.mkdir(parents=True,exist_ok=True)
                torch.save(best_state,dest/'model.pt')
                write(dest/'training_log.json',logs)
                meta=dict(task=task,family=family,training_seed=seed,coverage=coverage,history_slots=200 if task=='dqi' else 50,
                    raw_input_interface='four descriptors x ten channels' if task=='dqi' else 'BS true idle history, scalar shared across channels',
                    target_reference_mbps=c['dqi_reference_mbps'] if task=='dqi' else None,
                    target_definition='unchanged T00' if task=='dqi' else 'idle(u), history through u-1',
                    preprocessing='identity for binary histories' if pre is None else pre,
                    parameter_count=sum(p.numel() for p in model.parameters()),best_epoch=best_epoch,epochs_run=len(logs),
                    validation_loss=best,train_samples=len(tx),validation_samples=len(tvx),train_target_mean=train_mean,
                    config_hash=sha(CONFIG),training_sources=own_sources(),model_sha256=sha(dest/'model.pt'),
                    model_path=(dest/'model.pt').relative_to(root).as_posix(),training_seconds=time.perf_counter()-started,
                    runtime=identity['runtime'])
                write(marker,meta); records.append(meta)
                del model,optimizer
            del tx,ty,tvx,tvy
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    write(root/'training_summary.json',records)
    status('training_complete',models=len(records))


def seal_selection():
    c=cfg(); root=output()
    if (root/'study_frozen.json').exists():
        return require_frozen()
    records=read(root/'training_summary.json')
    expected=(len(c['dqi_candidates'])+len(c['occupancy_candidates']))*len(c['training_seeds'])
    if len(records)!=expected:
        raise ValueError('incomplete training comparison')
    for r in records:
        if r['training_sources']!=own_sources() or r['config_hash']!=sha(CONFIG) or sha(root/r['model_path'])!=r['model_sha256']:
            raise ValueError('training records do not match current frozen candidate sources')
    selected={}; family_scores={}
    for task in ['dqi','occupancy']:
        score={family:float(np.mean([r['validation_loss'] for r in records if r['task']==task and r['family']==family]))
               for family in c[task+'_candidates']}
        winner=min(score,key=lambda family:(score[family],family))
        representative=min([r for r in records if r['task']==task and r['family']==winner],
                           key=lambda r:(r['validation_loss'],r['training_seed']))
        selected[task]=dict(family=winner,training_seed=representative['training_seed'],model_path=representative['model_path'],
                            validation_loss=representative['validation_loss'],family_mean_validation_loss=score[winner])
        family_scores[task]=score
    files={p.relative_to(root).as_posix():sha(p) for p in (root/'models').rglob('*') if p.is_file()}
    for p in [root/'training_summary.json',root/'data_manifest.json']:
        files[p.relative_to(root).as_posix()]=sha(p)
    if (root/'data/dqi/confirmation').exists() or (root/'data/occupancy/confirmation').exists():
        raise ValueError('confirmation was accessed before model selection')
    receipt=dict(config_hash=sha(CONFIG),config=c,sources=own_sources(),
        protected=read(root/'initial_identity.json')['protected'],checkpoint_files=files,
        selected=selected,family_validation_scores=family_scores,selection_rule=c['selection'],
        sealed_unix=time.time(),confirmation_generated_before_seal=False)
    write(root/'study_frozen.json',receipt)
    status('selection_sealed',selected=selected)
    return receipt


def load_candidate(record,device):
    model=models.build(record['task'],record['family']).to(device)
    model.load_state_dict(torch.load(output()/record['model_path'],map_location=device,weights_only=True))
    state=models.freeze(model)
    pre=record.get('preprocessing') if record['task']=='dqi' else None
    return model,state,pre


def load_legacy(task,device):
    c=cfg(); path=ROOT/c['sources'][task]
    model=models.build(task,'legacy').to(device)
    model.load_state_dict(torch.load(path,map_location=device,weights_only=True))
    state=models.freeze(model)
    pre=read(ROOT/c['sources']['dqi_preprocessing']) if task=='dqi' else None
    return model,state,pre


def final_evaluate():
    frozen=require_frozen(); c=cfg(); root=output(); runtime()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    records=read(root/'training_summary.json'); output_rows=[]; diagnostics=[]
    for task in ['dqi','occupancy']:
        condition_key=task+'_confirmation'
        task_records=[r for r in records if r['task']==task]
        loaded={'legacy':(*load_legacy(task,device),None)}
        for record in task_records:
            name=f"{record['family']}_s{record['training_seed']}"
            loaded[name]=(*load_candidate(record,device),record)
        # Common train-only constant baseline fitted from mixed-coverage training traces.
        means=[r['train_target_mean'] for r in task_records if r['coverage']=='mixed']
        train_mean=np.asarray(means[0],float)
        for condition in c[condition_key]:
            for seed_index,seed in enumerate(c['confirmation_environment_seeds']):
                generation_condition=dict(condition,origin_stratum=seed_index%3) if task=='dqi' else condition
                path=data.save_trace(task,'confirmation',generation_condition,seed)
                a=data.load_trace(path); y=a['y']
                x=data.windows(a['features'] if task=='dqi' else a['idle'],200 if task=='dqi' else 50)
                predictions=metrics.baselines(task,a,train_mean)
                for name,(model,state,pre,record) in loaded.items():
                    xx=models.transform(x,pre) if task=='dqi' else x
                    tick=time.perf_counter()
                    p=models.infer(model,xx,device)
                    elapsed=time.perf_counter()-tick
                    predictions[name]=p if task=='dqi' else p.reshape(-1,10)
                    models.assert_frozen(model,state)
                    diagnostics.append(dict(task=task,condition=condition['name'],seed=seed,model=name,
                        input_abs_max=float(np.abs(xx).max()),input_abs_q99=float(np.quantile(np.abs(xx),.99)),
                        total_inference_seconds=elapsed,scalar_outputs=int(p.size),state_unchanged=True,
                        train_ranges_exceeded=None if task=='occupancy' else dict(
                            coherence_min=float(a['features'][:,:,3].min()),coherence_max=float(a['features'][:,:,3].max()))))
                dest=root/'predictions'/task/f"{condition['name']}_s{seed}.npz"
                dest.parent.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(dest,y=y,updates=data.UPDATES,**predictions)
                for name,p in predictions.items():
                    s=metrics.evaluate(p,y,task)
                    ref=metrics.independent(p,y,task)
                    error=max(abs(s[k]-v) for k,v in ref.items())
                    if error>1e-10:
                        raise ValueError('independent score mismatch')
                    record=loaded[name][3] if name in loaded else None
                    selected=frozen['selected'][task]
                    is_selected=(record is not None and record['family']==selected['family'] and record['training_seed']==selected['training_seed'])
                    row=dict(task=task,condition=condition['name'],category=condition['category'],seed=seed,model=name,
                        family=record['family'] if record else name,training_seed=record['training_seed'] if record else None,
                        selected=is_selected,independent_max_error=error,**s)
                    output_rows.append(row)
                    if 'schedule' in condition or condition.get('family')=='switch':
                        changes=[v[0] for v in condition.get('schedule',[])[1:]] if task=='dqi' else [condition['change']]
                        elapsed_ms=data.UPDATES-200
                        masks=[]
                        for start in range(0,5000,c['nonstationary_bins_ms']):
                            masks.append((f'bin_{start}_{start+c["nonstationary_bins_ms"]}',
                                          (elapsed_ms>=start)&(elapsed_ms<start+c['nonstationary_bins_ms'])))
                        for i,start in enumerate([0]+changes):
                            stop=(changes+[5000])[i]
                            masks.append((f'regime_{start}_{stop}',(elapsed_ms>=start)&(elapsed_ms<stop)))
                        if task=='dqi':
                            crossing=np.zeros(len(y),bool)
                            for change in changes:
                                crossing|=(elapsed_ms<change)&(elapsed_ms+99>=change)
                            masks += [('future_crosses_change',crossing),('future_within_regime',~crossing)]
                        for label,mask in masks:
                            if mask.any():
                                segment=dict(row,condition=condition['name']+'::'+label,
                                    parent_condition=condition['name'],segment=label,rows=int(mask.sum()))
                                segment.update(metrics.evaluate(p[mask],y[mask],task))
                                output_rows.append(segment)
                diagnostics.append(dict(task=task,condition=condition['name'],seed=seed,model='labels',**metrics.label_distribution(a)))
                if task=='occupancy' and condition.get('family')=='markov':
                    q=np.where(a['idle'][data.UPDATES-1],1-condition['p01'],condition['p10'])
                    analytic=[]
                    for name,p in predictions.items():
                        clipped=np.clip(p.astype(float),1e-7,1-1e-7)
                        kl=q*np.log(q/clipped)+(1-q)*np.log((1-q)/(1-clipped))
                        analytic.append(dict(model=name,conditional_excess_brier=float(((p-q)**2).mean()),
                                             conditional_kl=float(kl.mean())))
                    diagnostics.append(dict(task=task,condition=condition['name'],seed=seed,model='offline_markov_reference',
                        role='known mechanism for interpretation only; never supplied to models or baselines',
                        conditional_diagnostics=analytic))
            status('confirmation_condition_complete',task=task,condition=condition['name'],rows=len(output_rows))
        del loaded
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    write(root/'per_trace_results.json',output_rows)
    write(root/'diagnostics/confirmation_distributions.json',diagnostics)
    require_frozen()
    status('confirmation_evaluated',rows=len(output_rows))
