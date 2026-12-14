from __future__ import annotations
from contextlib import contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
import time

from cvn_rl.experiments.r5c2_v2.protocol import ROOT, read_json, write_json, file_hash, digest, resolve as resolve_first

CONFIG = 'configs/r2_r05c02_dqi_sensitivity_v2_backbones_v1.json'
DOC = ROOT / 'revision_round2/review_comments/action_plans/r5c2/design/first_round_backbones_v1'
ALIASES = {'lstm_ddqn': 'LSTM', 'ddqn_no_esn': 'DDQN'}


def path(value):
    p = Path(value)
    return (p if p.is_absolute() else ROOT / p).resolve()


def signed_write(p, value):
    result = {**value, 'content_hash': digest(value)}
    write_json(p, result)
    return result


def signed_read(p, signature=None):
    value = read_json(p)
    if value.get('content_hash') != digest({k: v for k, v in value.items() if k != 'content_hash'}):
        raise ValueError(f'content changed: {p}')
    if signature is not None and value.get('signature') != signature:
        raise ValueError(f'execution identity differs: {p}')
    return value


def tasks(cfg):
    return [{'id': f'{ALIASES[b]}_{cid}_s{s}', 'backbone': b, 'condition_id': cid, 'seed': s,
             'group': 'P' if cid == 'B00' else 'F', 'target_id': f'T{int(cid[1:]):02}' if cid.startswith('C') and int(cid[1:]) <= 10 else 'T00'}
            for b in cfg['backbones'] for cid in cfg['conditions'] for s in cfg['seeds']]


def cores(cfg):
    rows = []
    for seed in cfg['seeds']:
        rows.append({'id': f'train_s{seed}', 'seed': seed, 'slots': 30000, 'split': 'rl_train', 'policy_seed': seed})
        for e in range(5):
            rows.append({'id': f'eval_s{seed}_e{e}', 'seed': 600000 + seed * 100 + e, 'slots': 5500,
                         'split': 'held_out_eval', 'policy_seed': seed, 'episode': e})
    return rows


def core_path(ctx, row):
    return ctx['source'] / 'data/rl_physical/formal' / row['split'] / f"seed_{row['seed']}_slots_{row['slots']}"


def resolve(config=CONFIG):
    cfg = read_json(path(config))
    if cfg['version'] != 'first_round_backbone_extension_v1' or cfg['backbones'] != list(ALIASES):
        raise ValueError('wrong backbone extension')
    fixed = {'seeds': [1, 2, 3, 4, 5], 'conditions': ['B00'] + [f'C{i:02}' for i in range(19)],
             'train_slots': 30000, 'eval_episodes': 5, 'scored_slots': 5000, 'warmup_slots': 500,
             'research_evidence': True}
    if any(cfg[k] != v for k, v in fixed.items()):
        raise ValueError('first-round scope/budget must remain fixed')
    source = path(cfg['source_root']); root = path(cfg['output_root'])
    if source != ROOT / 'results/revision_round2/r2_r05c02_dqi_sensitivity_v2' or root == source or not root.is_relative_to(ROOT / 'results/revision_round2'):
        raise ValueError('isolated output and immutable first-round source required')
    first = read_json(source / 'resolved_protocol.json')
    if digest({k: v for k, v in first.items() if k not in {'protocol_hash', 'data_spec_hash'}}) != first['protocol_hash']:
        raise ValueError('first-round resolved protocol changed')
    current = resolve_first('configs/r2_r05c02_dqi_sensitivity_v2.json')
    if current != first:
        raise ValueError('current first-round sources/config differ from historical freeze')
    source_files = dict(first['source_hashes'])
    for rel in ['resolved_protocol.json', 'protocol_frozen.json', 'runs_frozen.json', 'model_index.json',
                'run_index.json', 'source_manifest.json', 'verification.json', 'data/preprocessing.json',
                'pilot/freshness_selection.json', 'pilot/baseline_equivalence.json']:
        p = source / rel; source_files[p.relative_to(ROOT).as_posix()] = file_hash(p)
    models = read_json(source / 'model_index.json')
    if set(models) != {f'T{i:02}' for i in range(11)}:
        raise ValueError('all eleven original models required')
    for model in models.values():
        if model['stage'] != 'formal' or model['status'] != 'completed':
            raise ValueError('original formal predictors required')
        p = path(model['model_path'])
        for f, h in [(p, model['model_sha256']), (p.with_suffix('.meta.json'), model['meta_sha256'])]:
            if file_hash(f) != h:
                raise ValueError('original model changed')
            source_files[f.relative_to(ROOT).as_posix()] = h
    extra = list(Path(__file__).parent.glob('*.py')) + [ROOT / x for x in [
        CONFIG, 'scripts/r5c2_dqi_first_round_backbones_v1.py', 'scripts/run_r5c2_dqi_first_round_backbones_v1.ps1',
        'scripts/monitor_r5c2_dqi_first_round_backbones_v1.ps1', 'tests/test_r5c2_first_round_backbones.py']]
    extra += [DOC / 'contract.md', DOC / 'implementation_plan.md']
    extra += list((ROOT/'src/cvn_rl/experiments/r5c2_controlled').rglob('*.py'))
    new_sources = {p.relative_to(ROOT).as_posix(): file_hash(p) for p in extra if p.is_file()}
    old_frozen = read_json(source / 'protocol_frozen.json')
    if old_frozen['protocol_hash'] != first['protocol_hash'] or old_frozen['stress_update_slots'] != 500:
        raise ValueError('first-round 500ms stress freeze required')
    input_spec = {'first_protocol_hash': first['protocol_hash'], 'source_files': source_files,
                  'models': models, 'cores': cores(cfg), 'conditions': first['conditions'], 'warmup_slots': 500,
                  'cache_fields_version': 1, 'cache_implementation_sha256': file_hash(Path(__file__).with_name('inputs.py'))}
    spec = {'config': cfg, 'input_signature': digest(input_spec), 'sources': new_sources,
            'tasks': tasks(cfg), 'original_source_files': source_files}
    return {'config': cfg, 'source': source, 'root': root, 'first': first, 'models': models,
            'input_spec': input_spec, 'input_signature': digest(input_spec), 'spec': spec,
            'signature': digest(spec), 'tasks': tasks(cfg), 'cores': cores(cfg)}


def verify_original(ctx, full=True):
    files = ctx['spec']['original_source_files'].copy()
    index = read_json(ctx['source'] / 'run_index.json')
    expected = {f'{cid}_s{s}' for cid in ctx['config']['conditions'] for s in ctx['config']['seeds']}
    if set(index) != expected or not read_json(ctx['source'] / 'verification.json')['passed']:
        raise ValueError('original full 100-task results required')
    for key, value in index.items():
        folder = ctx['source'] / 'rl_runs' / key
        result = read_json(folder / 'result.json')
        if value['status'] != 'completed' or result['protocol_hash'] != ctx['first']['protocol_hash']:
            raise ValueError('original result identity mismatch')
        for p, h in [(folder / 'result.json', value['result_hash']), (folder / 'policy.pt', result['policy_hash'])]:
            files[p.relative_to(ROOT).as_posix()] = h
    for row in ctx['cores']:
        folder = core_path(ctx, row); meta = read_json(folder / 'manifest.json')
        if (meta['slots'], meta['seed'], meta['split'], meta['future_slots']) != (row['slots'], row['seed'], row['split'], 0):
            raise ValueError('original physical core identity mismatch')
        files[(folder / 'manifest.json').relative_to(ROOT).as_posix()] = file_hash(folder / 'manifest.json')
        files[(folder / 'physical.npz').relative_to(ROOT).as_posix()] = meta['file_sha256']
    if full:
        for rel, h in files.items():
            if file_hash(ROOT / rel) != h:
                raise ValueError(f'original artifact changed: {rel}')
    return {'passed': True, 'files': files, 'original_policies': 100, 'models_reused': 11, 'physical_cores': 30}


def runtime(device, threads):
    import torch
    import numpy as np
    dev = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device)
    if dev.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA unavailable')
    return {'python': __import__('platform').python_version(), 'torch': torch.__version__, 'numpy': np.__version__,
            'device': str(dev), 'device_name': torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu',
            'cuda': torch.version.cuda, 'threads': threads,
            'cudnn_benchmark': torch.backends.cudnn.benchmark, 'cudnn_deterministic': torch.backends.cudnn.deterministic,
            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled()}


@contextmanager
def writer_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    f = (root / 'writer.lock').open('a+b')
    f.seek(0); f.write(b'0'); f.flush(); f.seek(0)
    if os.name == 'nt':
        import msvcrt
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            f.close(); raise RuntimeError('another writer holds this output root')
    else:
        import fcntl
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        yield
    finally:
        f.seek(0)
        if os.name == 'nt':
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        f.close()


class Progress:
    def __init__(self, ctx, stage):
        self.path = ctx['root'] / 'progress.json'; self.started = time.perf_counter()
        self.state = {'stage': stage, 'status': 'running', 'pid': os.getpid(), 'signature': ctx['signature'],
                      'started_utc': datetime.now(timezone.utc).isoformat(), 'completed_tasks': 0, 'total_tasks': 200,
                      'completed_episodes': 0, 'total_episodes': 1000}
        self.update()

    def update(self, **fields):
        self.state.update(fields)
        self.state.update(updated_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.perf_counter() - self.started)
        write_json(self.path, self.state)

    def finish(self, error=None):
        self.update(status='failed' if error else 'completed', error=str(error) if error else None)
