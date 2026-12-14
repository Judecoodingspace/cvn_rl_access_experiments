"""Digest-checked trusted local checkpoints with atomic generation pointers."""
import os
import pickle
from .protocol import inside, write, read, sha, CONTRACT
from .sources import verify_manifest


def save(folder,engine,sequence,sources=None,resume_eligible=True,observer=None):
    folder=inside(folder); folder.mkdir(parents=True,exist_ok=True)
    name=f'state_{sequence:08d}.pkl'; final=folder/name; temporary=folder/(name+'.partial')
    old=read(folder/'commit.json') if (folder/'commit.json').exists() else None
    # A newer, uncommitted generation is task-owned scratch and can be atomically replaced.
    inside(final,folder); inside(temporary,folder)
    if old and sequence<=old['sequence']:
        raise ValueError('checkpoint sequence must increase')
    with temporary.open('wb') as f:
        pickle.dump(engine,f,protocol=5); f.flush(); os.fsync(f.fileno())
    if observer:
        observer('temporary_complete')
    temporary.replace(final)
    ledger={'sequence':sequence,'controlled':engine.controlled,'t':engine.t,
            'episode_seed':engine.physical_seed,'physical_hash':engine.physical_hash,
            'counters':engine.total.export(),'har_remaining':engine.har_remaining}
    write(folder/f'ledger_{sequence:08d}.json',ledger)
    meta={'schema':'r5c1_resume_v1','contract_sha256':sha(CONTRACT),'sequence':sequence,
          'payload':name,'payload_sha256':sha(final),'sources':sources or {},
          'ledger':f'ledger_{sequence:08d}.json','ledger_sha256':sha(folder/f'ledger_{sequence:08d}.json'),
          'resume_eligible':resume_eligible}
    write(folder/'commit.json',meta)
    if observer:
        observer('committed_before_old_generation_removed')
    if old and old['payload']!=name:
        (folder/old['payload']).unlink(missing_ok=True)
    return meta


def load(folder,require_resume=True):
    folder=inside(folder); meta=read(folder/'commit.json')
    if meta['schema']!='r5c1_resume_v1' or meta['contract_sha256']!=sha(CONTRACT):
        raise ValueError('checkpoint contract/schema mismatch')
    if require_resume and not meta.get('resume_eligible',True):
        raise ValueError('compact final is evaluation-only')
    path=inside(folder/meta['payload'],folder)
    if sha(path)!=meta['payload_sha256'] or sha(folder/meta['ledger'])!=meta['ledger_sha256']:
        raise ValueError('checkpoint payload/ledger digest mismatch')
    verify_manifest(meta['sources'])
    with path.open('rb') as f:
        engine=pickle.load(f)  # Only a digest-verified, task-owned local artifact.
    return engine,meta
