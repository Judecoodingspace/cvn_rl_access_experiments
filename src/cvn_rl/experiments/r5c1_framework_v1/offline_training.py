"""One explicit supervised recipe; technical assets cannot become formal weights."""
import copy
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from cvn_rl.simulation.traffic import generate_occupancy
from .protocol import ROOT, contract, seed, initialized, CONTRACT, sha, digest, inside, write
from .predictors import MCP, occupancy_model
from .data import prepare_amplitudes


class Windows(Dataset):
    def __init__(self, arrays, kind, scale=None):
        self.arrays=arrays; self.kind=kind; self.scale=scale
        self.origins=[list(range(50 if kind=='PU' else 5,len(a),10)) for a in arrays]
        self.counts=np.cumsum([len(o)*(10 if kind=='PU' else a.shape[1]) for a,o in zip(arrays,self.origins)])

    def __len__(self):
        return int(self.counts[-1])

    def __getitem__(self, index):
        group=int(np.searchsorted(self.counts,index,side='right'))
        index-=int(self.counts[group-1]) if group else 0
        origins=self.origins[group]; v, oi=divmod(index,len(origins)); t=origins[oi]; a=self.arrays[group]
        if self.kind=='PU':
            return a[t-50:t,v,None].copy(),np.array([a[t,v]],np.float32)
        return np.array(a[t-5:t,v]/self.scale,np.float32),np.array(a[t,v]/self.scale,np.float32)


def fit(kind, folder, technical=False, progress=None):
    if kind not in ['PU','MCP']:
        raise ValueError('unknown predictor')
    c=contract(); recipe=c['proposed']['occupancy'] if kind=='PU' else c['quality']['MCP']
    folder=inside(folder); folder.mkdir(parents=True,exist_ok=True)
    if (folder/'meta.json').exists():
        raise FileExistsError('predictor already committed')
    stage='technical' if technical else 'formal'; begin=time.perf_counter(); scale=None
    training_files=[Path(__file__),Path(__file__).with_name('data.py'),Path(__file__).with_name('predictors.py'),
                    Path(__file__).with_name('protocol.py'),ROOT/'src/cvn_rl/simulation/traffic.py',
                    ROOT/'src/cvn_rl/predictors/attention_lstm.py']
    training_sources={p.relative_to(ROOT).as_posix():sha(p) for p in training_files}
    def heartbeat(phase,epoch=0,updates=0):
        state={'stage':stage,'kind':kind,'phase':phase,'epoch':epoch,'updates':updates,
               'wall_seconds':time.perf_counter()-begin,'contract_sha256':sha(CONTRACT)}
        write(folder/'training_progress.json',state)
        if progress:
            progress(state)
    heartbeat('data_preparation')
    init=seed(65105001,'A2' if kind=='PU' else 'B1') if technical else (65106002 if kind=='PU' else 65106001)
    if kind=='PU':
        arrays={}; sources=[]
        for split,values in [('train',c['seeds']['PU_train']),('val',c['seeds']['PU_val'])]:
            use=values[:2 if split=='train' else 1] if technical else values
            arrays[split]=[]
            for s in use:
                if technical:
                    s=seed(65105001 if split=='train' else 65105002,'A2',len(arrays[split]),'online')
                rng=np.random.default_rng(np.random.SeedSequence(s).spawn(12)[9])
                a=(~generate_occupancy(1000 if technical else 10000,10,{'family':'fixed_markov','p01':.2,'p10':.2},rng)).astype(np.float32)
                arrays[split].append(a); sources.append({'split':split,'seed':s,'slots':len(a)})
    else:
        entries,scale,sources=prepare_amplitudes(folder/'windows',technical)
        arrays={k:[np.load(p,mmap_mode='r',allow_pickle=False) for p in paths] for k,paths in entries.items()}
    datasets={k:Windows(v,kind,scale) for k,v in arrays.items()}
    generator=torch.Generator().manual_seed(init)
    batch=128 if kind=='PU' else 64
    loaders={k:DataLoader(v,batch_size=batch,shuffle=k=='train',num_workers=0,generator=generator if k=='train' else None) for k,v in datasets.items()}
    with initialized(init):
        model=occupancy_model() if kind=='PU' else MCP()
        optimizer=torch.optim.Adam(model.parameters(),lr=.001 if kind=='PU' else .005,weight_decay=0 if kind=='PU' else .0001)
        epochs=2 if technical else (80 if kind=='PU' else 10)
        best=float('inf'); best_state=None; stale=0; history=[]; updates=0
        for epoch in range(1,epochs+1):
            model.train()
            for x,y in loaders['train']:
                optimizer.zero_grad(set_to_none=True); prediction=model(x)
                loss=torch.nn.functional.binary_cross_entropy(prediction,y) if kind=='PU' else torch.nn.functional.mse_loss(prediction,y)
                if not torch.isfinite(loss):
                    raise ValueError('nonfinite supervised loss')
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True); optimizer.step(); updates+=1
                if updates%100==0:
                    heartbeat('training',epoch,updates)
            model.eval(); squared=0.; count=0
            with torch.no_grad():
                for x,y in loaders['val']:
                    squared+=float((model(x)-y).square().sum()); count+=y.numel()
            value=squared/count; history.append({'epoch':epoch,'validation':value,'updates':updates})
            if value<best:
                best=value; best_state=copy.deepcopy(model.state_dict()); selected=epoch; stale=0
            else:
                stale+=1
            print(f'{stage} {kind} epoch={epoch} validation={value:.8g}',flush=True)
            heartbeat('epoch_complete',epoch,updates)
            if kind=='PU' and stale>=10:
                break
    if best_state is None:
        raise ValueError('no finite validation model')
    temporary=folder/'model.partial.pt'; torch.save(best_state,temporary); temporary.replace(folder/'model.pt')
    meta={'kind':kind,'stage':stage,'research_evidence':not technical,'contract_sha256':sha(CONTRACT),
          'recipe_hash':digest(recipe),'recipe':recipe,'init_seed':init,'sources':sources,
          'scale':scale.tolist() if scale is not None else None,'train_samples':len(datasets['train']),
          'val_samples':len(datasets['val']),'selected_epoch':selected,'history':history,
          'updates':updates,'model_sha256':sha(folder/'model.pt'),'wall_seconds':time.perf_counter()-begin,
          'parameter_count':sum(v.numel() for v in best_state.values()),'device':'cpu','torch_threads':4,
          'model_dtype':'float32','torch_version':torch.__version__,'numpy_version':np.__version__,
          'training_sources':training_sources}
    if any(sha(ROOT/rel)!=value for rel,value in training_sources.items()):
        raise ValueError('supervised implementation changed during fitting')
    write(folder/'meta.json',meta)
    # Only this function's derived scratch is reclaimed, never the input archives.
    if kind=='MCP':
        del datasets,loaders,arrays
        for paths in entries.values():
            for p in paths:
                p.unlink()
    heartbeat('complete',epoch,updates)
    return meta
