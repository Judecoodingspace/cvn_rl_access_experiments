"""Sequential archive verification and train-only exact quantiles."""
from pathlib import Path
import time
import numpy as np
from cvn_rl.simulation.revision_physics import generate
from .protocol import ROOT, CONTRACT, contract, physical_entry, digest, read, sha, inside, write

ARCHIVE=ROOT/'results/revision_round2/r2_r05c02_dqi_sensitivity_v2/data'


def raw_archive(split, seed_value, verify=True):
    if split not in ['train','val'] or seed_value not in contract()['seeds']['MCP_archive_'+split]:
        raise ValueError('only registered original train/val archives are allowed')
    folder=ARCHIVE/'raw_labels'/split/f'seed_{seed_value}'
    prepared=read(ARCHIVE/'prepared_manifest.json')
    rel=(folder/'manifest.json').relative_to(ARCHIVE).as_posix()
    parent_files={name.replace('\\','/'):value for name,value in prepared['files'].items()}
    if sha(folder/'manifest.json') != parent_files[rel]:
        raise ValueError('raw parent manifest hash')
    meta=read(folder/'manifest.json'); entry=physical_entry()
    expected=digest({'physics':entry['physics'],'traffic':entry['traffic'],'packet':entry['packet_traffic'],
                     'vehicles':15,'channels':10,'slot':1.})
    if (meta['slots'],meta['future_slots'],meta['seed'],meta['split'],meta['spec_hash']) != (50000,200,seed_value,split,expected):
        raise ValueError('raw archive physical identity')
    if verify and sha(folder/'physical.npz')!=meta['file_sha256']:
        raise ValueError('raw NPZ payload hash')
    return folder/'physical.npz',meta


def audit_archives(progress=None):
    records=[]; start=time.perf_counter()
    for split in ['train','val']:
        for s in contract()['seeds']['MCP_archive_'+split]:
            path,meta=raw_archive(split,s)
            with np.load(path,allow_pickle=False) as z:
                shape=z['gain_bs_true'].shape
                if shape!=(50200,15,10):
                    raise ValueError('amplitude source shape')
            records.append({'split':split,'seed':s,'file_sha256':meta['file_sha256'],'shape':list(shape)})
            if progress:
                progress(len(records),25)
    return {'archives':records,'wall_seconds':time.perf_counter()-start,'test_payload_opened':False}


def cqi_scale(folder, technical=False):
    folder=inside(folder); folder.mkdir(parents=True,exist_ok=True)
    seeds=[65105001,65105002] if technical else [65101000+100*r+e for r in range(1,6) for e in range(1,61)]
    path=folder/'cqi_pool.npy'
    if path.exists():
        raise FileExistsError('uncommitted CQI scratch already exists')
    pool=np.lib.format.open_memmap(path,mode='w+',dtype=np.float64,shape=(len(seeds)*520*100,))
    entry=physical_entry(); cursor=0; identity=[]; start=time.perf_counter()
    try:
        for index,s in enumerate(seeds):
            b=generate(entry,s,5200,10,'technical' if technical else 'train')
            values=b.arrays['rate_mbps'][::10].reshape(-1)
            pool[cursor:cursor+len(values)]=values; cursor+=len(values)
            identity.append({'seed':s,'physical_hash':b.physical_hash()})
            if index%10==0:
                print(f'CQI physical pool {index+1}/{len(seeds)}',flush=True)
        pool.flush(); q=float(np.quantile(pool,.95,method='linear'))
    finally:
        del pool
        path.unlink()
    if not np.isfinite(q) or q<=0:
        raise ValueError('invalid CQI scale')
    result={'kind':'CQI','stage':'technical' if technical else 'formal','value':q,'samples':cursor,
            'identity':identity,'wall_seconds':time.perf_counter()-start,'validation_test_fit':False,
            'contract_sha256':sha(CONTRACT)}
    write(folder/'cqi.json',result)
    return result


def prepare_amplitudes(folder, technical=False):
    folder=inside(folder); folder.mkdir(parents=True,exist_ok=True)
    slots=2000 if technical else 50000
    groups={'train':[1001,1002] if technical else list(range(1001,1021)),
            'val':[2001] if technical else list(range(2001,2006))}
    scratch=folder/'amplitude_quantile.npy'
    if scratch.exists():
        raise FileExistsError('uncommitted amplitude scratch exists')
    pool=np.lib.format.open_memmap(scratch,mode='w+',dtype=np.float64,shape=(len(groups['train'])*slots*10,10))
    entries={'train':[],'val':[]}; sources=[]; cursor=0
    try:
        for split,seeds in groups.items():
            for s in seeds:
                path,meta=raw_archive(split,s)
                with np.load(path,allow_pickle=False) as z:
                    gain=z['gain_bs_true']
                if gain.shape!=(50200,15,10) or np.any(gain<0) or not np.all(np.isfinite(gain)):
                    raise ValueError('gain units/finite/domain')
                amplitude=np.sqrt(gain[:slots,:10])
                if split=='train':
                    flat=amplitude.reshape(-1,10); pool[cursor:cursor+len(flat)]=flat; cursor+=len(flat)
                target=folder/f'{split}_{s}.npy'; np.save(target,amplitude.astype(np.float32),allow_pickle=False)
                entries[split].append(target)
                sources.append({'split':split,'seed':s,'payload_sha256':meta['file_sha256'],'selected_slots':slots})
                print(f'MCP archive {split}/{s} verified and indexed',flush=True)
        pool.flush(); scale=np.array([np.quantile(pool[:,m],.95,method='linear') for m in range(10)])
    finally:
        del pool
        scratch.unlink()
    if np.any(scale<=0) or not np.all(np.isfinite(scale)):
        raise ValueError('MCP amplitude scale')
    return entries,scale,sources
