from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path

from cvn_rl.experiments.r5c2_v2.protocol import (
    ROOT, digest, file_hash, project_path, read_json, resolve, write_json,
)

DEFAULT_CONFIG = 'configs/r2_r05c02_training_diagnosis_v1.json'


def tasks(config):
    rows = []
    for p in config['policy_seeds']:
        for x in config['train_trace_seeds']:
            for system in ('C00', 'B00'):
                rows.append(dict(task_id=f'A_{system}_p{p}_x{x}', arm='A', system=system,
                                 policy_seed=p, train_trace_seed=x, train_pool_id=f'X{x}',
                                 cqi_reference_kind='original_t00', organization='continuous'))
    for arm, scale, organization in [('B', 'raw_link_q95', 'continuous'),
                                      ('C', 'original_t00', 'six_episodes'),
                                      ('D', 'raw_link_q95', 'six_episodes')]:
        for p in config['policy_seeds']:
            for system in ('C00', 'B00'):
                rows.append(dict(task_id=f'{arm}_{system}_p{p}_x1', arm=arm, system=system,
                                 policy_seed=p, train_trace_seed=1 if organization == 'continuous' else None,
                                 train_pool_id='X1' if organization == 'continuous' else 'SHORT6',
                                 cqi_reference_kind=scale, organization=organization))
    return rows


def source_hashes(formal):
    sources = dict(formal['source_hashes'])
    for path in Path(__file__).parent.glob('*.py'):
        sources[path.relative_to(ROOT).as_posix()] = file_hash(path)
    for name in ('scripts/r5c2_training_diagnosis_v1.py',
                 'scripts/run_r5c2_training_diagnosis_v1.ps1',
                 'scripts/monitor_r5c2_training_diagnosis_v1.ps1',
                 'tests/test_r5c2_training_diagnostics.py'):
        sources[name] = file_hash(ROOT / name)
    return sources


def load_context(config_path=DEFAULT_CONFIG, require_prepared=True, require_frozen=False):
    config_path = project_path(config_path).resolve()
    config = read_json(config_path)
    if config['version'] != 'r5c2_training_diagnosis_v1':
        raise ValueError('unexpected diagnostic version')
    root = project_path(config['output_root']).resolve()
    formal_root = project_path(config['formal_root']).resolve()
    if (not root.is_relative_to(ROOT / 'results/revision_round2')
            or root == formal_root or root.is_relative_to(formal_root)):
        raise ValueError('independent revision output directory required')
    expected = dict(policy_seeds=[1, 2, 3, 4, 5], train_trace_seeds=[1, 2, 3, 4, 5],
                    short_episode_seeds=list(range(710101, 710107)),
                    validation_seeds=list(range(820101, 820106)), train_slots=30000,
                    short_episode_slots=5000, checkpoint_every=5000,
                    evaluation_warmup_slots=500, evaluation_scored_slots=5000,
                    cq_reference_quantile=.95, device='cuda')
    for key, value in expected.items():
        if config[key] != value:
            raise ValueError(f'fixed diagnostic design mismatch: {key}')
    formal = read_json(formal_root / 'resolved_protocol.json')
    current = resolve(ROOT / 'configs/r2_r05c02_dqi_sensitivity_v2.json')
    if current['protocol_hash'] != formal['protocol_hash']:
        raise ValueError('frozen source/config dependencies changed; coordinate parallel work first')
    if not read_json(formal_root / 'verification.json')['passed']:
        raise ValueError('formal verification must have passed')
    sources = source_hashes(formal)
    sources[config_path.relative_to(ROOT).as_posix()] = file_hash(config_path)
    changed = [name for name, h in sources.items() if file_hash(ROOT / name) != h]
    if changed:
        raise ValueError(f'source changed: {changed}')
    ctx = dict(config=config, root=root, formal_root=formal_root, formal=formal,
               sources=sources, tasks=tasks(config), config_path=config_path)
    if require_prepared:
        prep = read_json(root / 'prepared.json')
        if prep['config'] != config or prep['source_hashes'] != sources:
            raise ValueError('prepared data belong to different code/config; use another output version')
        if prep['signature'] != digest({k: v for k, v in prep.items() if k != 'signature'}):
            raise ValueError('prepared manifest content changed')
        ctx['prepared'] = prep
    if require_frozen:
        frozen = read_json(root / 'diagnostic_frozen.json')
        if frozen['signature'] != ctx['prepared']['signature']:
            raise ValueError('matching diagnostic freeze required')
        verify_files(frozen['gate_files'])
    return ctx


def verify_files(files):
    changed = [name for name, h in files.items()
               if not project_path(name).is_file() or file_hash(project_path(name)) != h]
    if changed:
        raise ValueError(f'frozen dependencies changed: {changed[:8]}')


def verify_dependencies(ctx, include_data=False):
    verify_files(ctx['sources'])
    if 'prepared' in ctx:
        verify_files(ctx['prepared']['input_artifacts'])
        if include_data:
            verify_files(ctx['prepared']['cache_artifacts'])


def signed_write(path, result):
    result = {k: v for k, v in result.items() if k != 'content_hash'}
    result['content_hash'] = digest(result)
    write_json(path, result)
    return result


def signed_read(path, signature):
    result = read_json(path)
    if result['signature'] != signature or result['content_hash'] != digest(
            {k: v for k, v in result.items() if k != 'content_hash'}):
        raise ValueError(f'incompatible or corrupted result: {path}')
    return result


def timestamp():
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


@contextmanager
def execution_lock(root):
    """One writer process per diagnostic bundle, released after interruption."""
    import msvcrt
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'execution.lock').open('a+b') as stream:
        stream.seek(0)
        if stream.read(1) == b'':
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError('another diagnostic stage is running in this output directory') from error
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def progress(ctx, stage, status, **extra):
    write_json(ctx['root'] / 'progress.json', dict(stage=stage, status=status,
               pid=os.getpid(), updated=timestamp(), signature=ctx.get('prepared', {}).get('signature'), **extra))
