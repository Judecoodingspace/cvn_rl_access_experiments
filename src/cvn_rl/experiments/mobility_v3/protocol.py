"""Immutable inputs, isolated outputs, signatures and nonblocking writer lock."""
import hashlib
import json
import os
import platform
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DOC = ROOT/'revision_round2/review_comments/action_plans/r2c5_mobility'
METHODS = ['proposed_esn_ddqn', 'ddqn_no_esn', 'lstm_ddqn', 'dyna_esn_B_mobility77']
NEW = METHODS[1:]
CONFIG = ROOT/'configs/r2c5_mobility_v3.json'


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, allow_nan=False).encode()).hexdigest()


def write(p, data):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name+f'.partial_{os.getpid()}')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    os.replace(tmp, p)


def verify(files):
    for name, expected in files.items():
        p = Path(name); p = p if p.is_absolute() else ROOT/p
        if not p.is_file() or sha(p) != expected:
            raise ValueError(f'protected/source file differs: {p}')


def context(preflight=False):
    import numpy as np
    import torch
    cfg = read(CONFIG); contract = read(ROOT/cfg['contract'])
    if contract['methods'] != METHODS or contract['budget']['new_evaluation_episodes'] != 750:
        raise ValueError('four-method contract differs')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; no fallback')
    torch.set_num_threads(cfg['torch_threads'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    guard = read(DOC/'audits/dyna77_compatibility_audit_20261018.json')['protected_files']
    guard.update(contract['scope_revision']['upstream_hashes'])
    paths = list(Path(__file__).parent.glob('*.py'))
    paths += [CONFIG, ROOT/cfg['contract'], DOC/'design/experiment_contract_v3_four_methods_20261018.md',
              DOC/'design/implementation_plan_v3_20261018.md']
    paths += [ROOT/x for x in ['scripts/mobility_v3.py', 'scripts/run_mobility_v3.ps1',
              'scripts/monitor_mobility_v3.ps1', 'tests/test_mobility_v3.py']]
    sources = {p.relative_to(ROOT).as_posix():sha(p) for p in paths}
    runtime = dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                   gpu=torch.cuda.get_device_name(0), torch_threads=torch.get_num_threads(), blas_threads=1)
    signature = digest(dict(contract=contract, sources=sources, protected_files=guard, runtime=runtime))
    root = ROOT/cfg['preflight_root' if preflight else 'output_root']
    if preflight: root = root/('attempt_'+signature[:12])
    return dict(config=cfg, contract=contract, sources=sources, protected=guard, signature=signature,
                runtime=runtime, preflight=preflight, root=root)


def save(ctx, path, data):
    payload = {**data, 'signature':ctx['signature'], 'preflight':ctx['preflight']}
    payload.pop('content_hash', None)  # Imported records have their own old seal.
    payload['content_hash'] = digest(payload)
    write(path, payload)
    return payload


def load(ctx, path):
    value = read(path)
    if value.get('signature') != ctx['signature'] or value.get('preflight') != ctx['preflight']:
        raise ValueError(f'artifact namespace/signature differs: {path}')
    if digest({k:v for k,v in value.items() if k!='content_hash'}) != value.get('content_hash'):
        raise ValueError(f'artifact content differs: {path}')
    return value


def progress(ctx, stage, **values):
    write(ctx['root']/'progress.json', dict(signature=ctx['signature'], preflight=ctx['preflight'],
        stage=stage, updated=time.strftime('%Y-%m-%d %H:%M:%S'), pid=os.getpid(), **values))
    line = time.strftime('%H:%M:%S')+' '+stage+' '+json.dumps(values, ensure_ascii=False)
    print(line, flush=True)
    with (ctx['root']/'run.log').open('a', encoding='utf-8') as f:
        f.write(line+'\n')


@contextmanager
def lock(ctx):
    import msvcrt
    ctx['root'].mkdir(parents=True, exist_ok=True)
    with (ctx['root']/'writer.lock').open('a+b') as f:
        f.seek(0); f.write(b'1'); f.flush(); f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def require_release(ctx):
    r = read(ROOT/ctx['config']['release'])
    if not r.get('passed') or r['signature'] != ctx['signature']:
        raise ValueError('matching real preflight release required')
    receipt = ROOT/r['receipt']
    if sha(receipt) != r['receipt_sha256']:
        raise ValueError('preflight receipt changed')
