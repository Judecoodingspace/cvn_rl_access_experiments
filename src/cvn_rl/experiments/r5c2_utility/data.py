from pathlib import Path
import time
import numpy as np
from cvn_rl.experiments.r5c2_v2.physics import generate,save_bundle,load_bundle,PhysicalBundle
from cvn_rl.experiments.r5c2_v2.data import target_values
from cvn_rl.experiments.r5c2_v2.runner import model_for,configure_trace
from cvn_rl.experiments.r5c2_v2.guidance import freshness
from cvn_rl.experiments.r5c2_v2.environment import STATE
from cvn_rl.experiments.r5c2_training_diagnostics.data import GUIDANCE_FIELDS,load_trace as old_load
from .protocol import read_json,write_json,file_hash,array_hash,digest,verify,progress,ROOT


def observed(bundle):
    return PhysicalBundle({k:v[:bundle.slots].copy() for k,v in bundle.arrays.items()},
        bundle.slots,0,bundle.seed,bundle.split,bundle.spec_hash)


def check_prefix(extended,original):
    if extended.spec_hash!=original.spec_hash or extended.slots!=original.slots or set(extended.arrays)!=set(original.arrays):
        raise ValueError('physical prefix identity changed')
    for k,a in original.arrays.items():
        b=extended.arrays[k][:original.slots]
        if a.dtype!=b.dtype or a.shape!=b.shape or not np.array_equal(a,b): raise ValueError(f'physical prefix changed: {k}')
    if observed(extended).physical_hash()!=original.physical_hash(): raise ValueError('prefix hash changed')


def oracle_guidance(bundle,learned,condition,reference,fresh_config):
    source=learned['dqi_source_slot']; updates=np.unique(source[source>=0])
    if len(updates) and updates[-1]+int(condition['horizon_ms'])>len(bundle.arrays['rate_mbps']):
        raise ValueError('oracle future tail too short')
    z=target_values(bundle,updates-1,condition)
    if not np.all(np.isfinite(z)): raise ValueError('oracle future target missing; availability must not depend on future validity')
    values=np.clip(z/reference,0,1); raw=np.full(source.shape,.5)
    for m in range(raw.shape[1]):
        mask=source[:,m]>=0
        raw[mask,m]=values[np.searchsorted(updates,source[mask,m]),m]
    rho=np.zeros(source.shape)
    for m in range(raw.shape[1]):
        mask=source[:,m]>=0; rho[mask,m]=bundle.arrays['rho'][source[mask,m]-1,m]
    f=freshness(raw,learned['dqi_age'],rho,fresh_config['t_min_ms'],fresh_config['t_max_ms'],1.,'exp')
    out={k:v.copy() for k,v in learned.items()}
    out['dqi_predicted']=raw
    out['fresh_dqi']=np.where(source>=0,f['fresh'],.5)
    if not np.array_equal(f['validity_ms'][source>=0],learned['dqi_validity_slots'][source>=0]):
        raise ValueError('oracle timing/coherence differs from Full')
    return out,dict(updates=len(updates),target_start=updates.tolist(),target_end=(updates+99).tolist(),
                    input_anchor=(updates-1).tolist(),target_finite=True,access_vehicles=10,pretrainer_vehicles=15)


def prepare(ctx):
    root=ctx['root']; marker=root/'prepared.json'
    if marker.exists():
        from .protocol import load_context
        old=load_context(prepared=True); verify(old,True)
        return dict(reused=True,signature=old['prepared']['signature'])
    import torch
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; no silent device change')
    torch.set_num_threads(ctx['config']['torch_threads'])
    d=ctx['diagnosis']; c=ctx['config']; p=ctx['formal']; e=p['entry']
    oldrows=d['prepared']['traces']; oldseeds={r['seed'] for r in oldrows}
    if oldseeds & set(c['evaluation_seeds']): raise ValueError('new test seeds overlap old pools')
    artifacts={str(d['root']/n):file_hash(d['root']/n) for n in ('prepared.json','diagnostic_frozen.json')}
    predictor,models=model_for(p,'T00','formal'); refs=d['prepared']['references']
    if not np.isclose(refs['raw_link_q95'],49.74780576532864) or not np.isclose(refs['original_t00'],.7980265021324158):
        raise ValueError('original scaling changed')
    condition=p['conditions'][0]; policies=[]
    for g,system in [('P','B00'),('F','C00')]:
        for seed in c['policy_seeds']:
            tid=f'D_{system}_p{seed}_x1'; path=d['root']/'training'/tid/'result.json'
            from .protocol import signed_read
            run=signed_read(path,d['prepared']['signature']); cp=run['checkpoints'][-1]
            if run['train_slots']!=30000 or cp['learning_step']!=30000 or file_hash(cp['path'])!=cp['file_sha256']:
                raise ValueError('D policy mismatch')
            artifacts[str(path)]=file_hash(path); artifacts[cp['path']]=cp['file_sha256']
            policies.append(dict(group=g,policy_seed=seed,old_task=run['task'],checkpoint=cp,
                                 original_result=str(path)))
    specs=[('train',s,5000,f'S{s}') for s in c['train_seeds']]
    specs+=[('pilot_validation',c['pilot_validation_seed'],5500,f"V{c['pilot_validation_seed']}")]
    specs+=[('test',s,5500,None) for s in c['evaluation_seeds']]
    rows=[]; caches={}; started=time.perf_counter()
    for i,(kind,seed,slots,oldid) in enumerate(specs):
        progress(ctx,'prepare-data','running',current=f'{kind}/{seed}',completed=i,total=len(specs))
        original=next((r for r in oldrows if r['trace_id']==oldid),None)
        split=read_json(Path(original['path'])/'manifest.json')['split'] if original else 'utility_held_out_test'
        path=root/'data/physical'/f'{kind}_{seed}'
        if not (path/'manifest.json').exists(): save_bundle(path,generate(e,seed,slots,10,split,100))
        b=load_bundle(path)
        if (b.seed,b.slots,b.future_slots,b.split)!=(seed,slots,100,split): raise ValueError('physical cache identity mismatch')
        prefix=observed(b)
        if original:
            oldb,oldtr=old_load(original)
            check_prefix(b,oldb)
            learned={k:getattr(oldtr,k).copy() for k in GUIDANCE_FIELDS}
            for name in ('manifest.json','physical.npz'):
                artifacts[str(Path(original['path'])/name)]=file_hash(Path(original['path'])/name)
            artifacts[original['guidance_path']]=original['guidance_file_hash']
        else:
            tr,_,_=configure_trace(prefix,e,predictor,condition,10,False)
            learned={k:getattr(tr,k).copy() for k in GUIDANCE_FIELDS}
        oracle,audit=oracle_guidance(b,learned,condition,refs['original_t00'],e['freshness'])
        gp=root/'data/guidance'/f'{kind}_{seed}.npz'; gp.parent.mkdir(parents=True,exist_ok=True)
        packed={f'F__{k}':v for k,v in learned.items()}; packed.update({f'O__{k}':v for k,v in oracle.items()})
        np.savez_compressed(gp,**packed)
        for f in (path/'manifest.json',path/'physical.npz',gp): caches[str(f)]=file_hash(f)
        rows.append(dict(kind=kind,seed=seed,slots=slots,path=str(path),guidance_path=str(gp),
            physical_hash=b.physical_hash(),prefix_hash=prefix.physical_hash(),guidance_hash=array_hash(packed),
            prefix_verified=bool(original),oracle_audit=audit))
        print(f'prepare-data {i+1}/{len(specs)} {kind} {seed}',flush=True)
    for k,v in d['prepared']['input_artifacts'].items():
        if 'model' in k or k.endswith('preprocessing.json'): artifacts[k]=v
    prep=dict(config=c,source_hashes=ctx['sources'],input_artifacts=artifacts,cache_artifacts=caches,
        references=refs,traces=rows,reused_policies=policies,
        observation_definition=dict(state_fields=STATE,neutral_fresh_dqi=.5,group_semantics='contract v1',
                                    real_input_cutoff='t-1',oracle_target='t..t+99',environment_future_slots=0),
        prepare_seconds=time.perf_counter()-started,created=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        runtime=dict(torch=torch.__version__,device=torch.cuda.get_device_name(0)))
    verify(ctx); prep['signature']=digest(prep); write_json(marker,prep); ctx['prepared']=prep
    import pandas as pd
    pd.DataFrame(ctx['tasks']).to_csv(root/'tasks.csv',index=False)
    pd.DataFrame([{k:v for k,v in r.items() if k!='oracle_audit'} for r in rows]).to_csv(root/'trace_manifest.csv',index=False)
    progress(ctx,'prepare-data','completed',completed=len(rows),total=len(rows))
    return dict(signature=prep['signature'],traces=len(rows),reused_policies=len(policies),prefix_checks=7)


def load_trace(item,group):
    b=load_bundle(item['path'])
    if b.physical_hash()!=item['physical_hash']: raise ValueError('physical cache hash changed')
    prefix=observed(b)
    if prefix.physical_hash()!=item['prefix_hash']: raise ValueError('observed prefix changed')
    tr=prefix.trace()
    with np.load(item['guidance_path'],allow_pickle=False) as z: packed={k:z[k] for k in z.files}
    if array_hash(packed)!=item['guidance_hash']: raise ValueError('guidance cache changed')
    tag='O' if group=='O' else 'F'
    for k in GUIDANCE_FIELDS: getattr(tr,k)[:]=packed[f'{tag}__{k}']
    if group=='P': tr.dqi_source_slot[:]=-1
    if prefix.future_slots or len(tr.quality_lookahead_mbps): raise AssertionError('future tail exposed to environment')
    return prefix,tr
