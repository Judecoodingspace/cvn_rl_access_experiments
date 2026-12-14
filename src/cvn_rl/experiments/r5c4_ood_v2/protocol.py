"""Source identities, isolated paths, durable commits and read-only monitoring."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import shutil
import time
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DOC = ROOT / 'revision_round2/review_comments/action_plans/r5c4_ood'
CONFIG = ROOT / 'configs/r5c4_predictor_ood_v2.json'
CASES = ['R0','P1','P2','P3','M1','M2','M3','C1','C2','S1','S2','L1','L2','J1']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def stamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def replace(source, target):
    for attempt in range(6):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(.05 * 2**attempt)


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.partial_{os.getpid()}')
    with tmp.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    replace(tmp, path)


def verify_files(files):
    for path, expected in files.items():
        p = Path(path)
        p = p if p.is_absolute() else ROOT / p
        if not p.is_file() or sha(p) != expected:
            raise ValueError(f'source/artifact changed: {p}')


def array_hash(*arrays):
    import numpy as np
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def context(preflight=False, root_override=None):
    import numpy as np
    import scipy
    import torch
    cfg = read(CONFIG)
    c = read(ROOT / cfg['contract'])
    approval = read(ROOT / cfg['acceptance'])
    verify_files({approval['contract_markdown']:approval['contract_markdown_sha256'],
                  approval['contract_json']:approval['contract_json_sha256'],
                  approval['implementation_plan']:approval['implementation_plan_sha256']})
    if [r['id'] for r in c['cases']] != CASES or c['data']['test_seeds'] != list(range(941401,941406)):
        raise ValueError('case/seed whitelist differs from accepted protocol')
    if c['budget']['logical_cases'] != 70 or c['data']['total_slots'] != 5300:
        raise ValueError('scientific budget changed')
    if any(c['scope'][k] for k in ['predictor_training','rl_training','rl_rollouts']):
        raise ValueError('this evaluator permits no training/policy rollout')
    if cfg['device'] != 'cpu' or cfg['torch_threads'] != 1 or cfg['blas_threads'] != 1:
        raise ValueError('registered CPU/thread backend required')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.mkldnn.enabled = True
    runtime = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                   torch=torch.__version__, cpu=platform.processor(), platform=platform.platform(),
                   device='cpu', dtype='float32', torch_threads=1, blas_threads=1,
                   batch_size=cfg['batch_size'])
    paths = [CONFIG, ROOT/cfg['contract'], ROOT/cfg['acceptance'],
             ROOT/approval['contract_markdown'], ROOT/approval['implementation_plan']]
    paths += list(Path(__file__).parent.glob('*.py'))
    paths += list((ROOT/'tests').glob('test_r5c4_ood_v2*.py'))
    paths += [ROOT/'scripts'/name for name in ['r5c4_predictor_ood_v2.py', 'run_r5c4_predictor_ood_v2.ps1', 'monitor_r5c4_predictor_ood_v2.ps1']]
    paths += [ROOT/p for p in [
        'src/cvn_rl/simulation/revision_physics.py','src/cvn_rl/simulation/revision_physics_spec.py',
        'src/cvn_rl/simulation/dqi_labels.py','src/cvn_rl/predictors/attention_lstm.py',
        'src/cvn_rl/predictors/frozen_predictor.py','src/cvn_rl/experiments/r5c2_v2/predictor.py',
        'src/cvn_rl/experiments/r5c2_v2/protocol.py','src/cvn_rl/experiments/r5c2_v2/data.py',
        'configs/r2_r05c02_dqi_sensitivity_v2.json']]
    for m in c['models'].values():
        paths += [ROOT/m['path'], (ROOT/m['path']).with_suffix('.meta.json')]
    paths += [ROOT/c['models']['dqi']['preprocessing_path'],
              ROOT/'results/revision_round2/r2_r05c02_dqi_sensitivity_v2/data/prepared_manifest.json',
              DOC/'audits/historical_fig4_rows_20261018.csv']
    sources = {p.relative_to(ROOT).as_posix():sha(p) for p in paths}
    signature = digest(dict(contract=c, sources=sources, runtime=runtime))
    root = ROOT/cfg['preflight_root' if preflight else 'output_root']
    if preflight:
        root = root/f'attempt_{signature[:12]}'
    if root_override is not None:
        root = Path(root_override).resolve()
        if not preflight or not root.is_relative_to((ROOT/'tmp').resolve()):
            raise ValueError('test override must be an isolated workspace/tmp preflight path')
    return dict(cfg=cfg, contract=c, sources=sources, runtime=runtime, signature=signature,
                root=root.resolve(), preflight=preflight, started=time.perf_counter())


def inside(ctx, relative):
    p = (ctx['root']/relative).resolve()
    if not p.is_relative_to(ctx['root']):
        raise ValueError('output escapes isolated root')
    return p


def seal(ctx, path, payload):
    payload = dict(payload, signature=ctx['signature'], preflight=ctx['preflight'],
                   research_evidence=not ctx['preflight'])
    payload.pop('content_hash', None)
    payload['content_hash'] = digest(payload)
    write(path, payload)
    return payload


def load_seal(ctx, path):
    p = read(path)
    if p.get('signature') != ctx['signature'] or p.get('preflight') != ctx['preflight']:
        raise ValueError(f'namespace/signature mismatch: {path}')
    if digest({k:v for k,v in p.items() if k != 'content_hash'}) != p.get('content_hash'):
        raise ValueError(f'invalid artifact seal: {path}')
    return p


def save_bundle(ctx, relative, arrays, metadata):
    import numpy as np
    directory = inside(ctx, relative)
    directory.mkdir(parents=True, exist_ok=True)
    p = directory/'arrays.npz'
    temp = p.with_name(p.name+f'.partial_{os.getpid()}')
    with temp.open('wb') as stream:
        np.savez(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    replace(temp, p)
    return seal(ctx, directory/'manifest.json', dict(metadata, file_sha256=sha(p),
        arrays={k:dict(shape=list(v.shape),dtype=str(v.dtype),hash=array_hash(v)) for k,v in arrays.items()}))


def load_bundle(ctx, relative):
    import numpy as np
    directory = inside(ctx, relative)
    m = load_seal(ctx, directory/'manifest.json')
    if sha(directory/'arrays.npz') != m['file_sha256']:
        raise ValueError(f'array file damaged: {directory}')
    with np.load(directory/'arrays.npz', allow_pickle=False) as z:
        a = {k:z[k] for k in z.files}
    if set(a) != set(m['arrays']):
        raise ValueError('array member schema mismatch')
    for k,v in a.items():
        if list(v.shape) != m['arrays'][k]['shape'] or array_hash(v) != m['arrays'][k]['hash']:
            raise ValueError('array schema/content mismatch')
    return a,m


def rss_mib():
    if os.name == 'nt':
        class Counters(ctypes.Structure):
            _fields_ = [('cb',ctypes.c_ulong),('faults',ctypes.c_ulong)] + [(n,ctypes.c_size_t) for n in
                ['peak','working','peak_paged','paged','peak_nonpaged','nonpaged','pagefile','peak_pagefile']]
        x = Counters()
        x.cb = ctypes.sizeof(x)
        ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        inspect_memory = ctypes.windll.psapi.GetProcessMemoryInfo
        inspect_memory.argtypes = [ctypes.c_void_p,ctypes.c_void_p,ctypes.c_ulong]
        if not inspect_memory(handle,ctypes.byref(x),x.cb):
            raise OSError('cannot inspect process memory')
        return x.peak / 1048576
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024


def disk_bytes(root):
    return sum(p.stat().st_size for p in Path(root).rglob('*') if p.is_file())


def resources(ctx, check_disk=True):
    rss = rss_mib()
    size = disk_bytes(ctx['root']) if check_disk else 0
    if rss > ctx['cfg']['max_rss_mib'] or size > ctx['cfg']['max_output_mib']*1048576:
        raise RuntimeError('registered RSS/output budget exceeded')
    return dict(peak_rss_mib=rss, output_bytes=size)


def progress(ctx, stage, **fields):
    path=inside(ctx,'progress.json')
    previous=read(path) if path.exists() else {}
    if previous.get('task') != fields.get('task',previous.get('task')) or 'forward' not in stage:
        previous.pop('updates',None); previous.pop('total_updates',None)
    value = dict(previous, signature=ctx['signature'], preflight=ctx['preflight'], pid=os.getpid(),
                 updated=stamp(), stage=stage, elapsed_s=time.perf_counter()-ctx['started'],
                 **fields)
    value.update(completed_dqi_owners=len(list(inside(ctx,'predictions/dqi').glob('*/manifest.json'))),
                 completed_occupancy_owners=len(list(inside(ctx,'predictions/occupancy').glob('*/manifest.json'))),
                 expected_dqi_owners=9 if ctx['preflight'] else 35,
                 expected_occupancy_owners=7 if ctx['preflight'] else 25)
    if stage in ['case_complete','skip_completed']:
        value['last_committed_task']=fields['task']
    write(path, value)
    if fields.get('announce',False):
        print(json.dumps(value,ensure_ascii=False),flush=True)
    resources(ctx,check_disk=False)


@contextmanager
def writer(ctx):
    import msvcrt
    ctx['root'].mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(ctx['root']).free < ctx['cfg']['min_free_disk_mib']*1048576:
        raise RuntimeError('less than registered free disk requirement')
    with inside(ctx,'writer.lock').open('a+b') as stream:
        if stream.seek(0,2) == 0:
            stream.write(b'1'); stream.flush()
        stream.seek(0)
        msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        try:
            marker = inside(ctx,'run_identity.json')
            if marker.exists():
                load_seal(ctx,marker)
            else:
                seal(ctx,marker,dict(sources=ctx['sources'],runtime=ctx['runtime'],created=stamp()))
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)


def require_release(ctx):
    release = read(ROOT/ctx['cfg']['release'])
    if not release.get('passed') or release.get('signature') != ctx['signature']:
        raise ValueError('a matching real preflight release is required')
    verify_files(release['evidence_files'])
    receipt = load_seal(ctx | {'preflight':True}, ROOT/release['receipt'])
    if not all(receipt['gates'].values()):
        raise ValueError('incomplete preflight gates')
    verify_files(ctx['sources'])
    return release
