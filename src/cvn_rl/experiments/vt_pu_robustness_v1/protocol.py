from __future__ import annotations

import csv
import os
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from cvn_rl.simulation.revision_physics_spec import digest, file_hash, read_json, write_json

ROOT = Path(__file__).resolve().parents[4]
VERSION = 'vt_pu_robustness_v1'
DEFAULT_CONFIG = 'configs/r2_r02c01_r05c03_vt_pu_robustness_v1.json'
DOC = ROOT / 'revision_round2/review_comments/action_plans/r2c1_r5c3_vt_pu_robustness'


def project_path(value):
    p = Path(value)
    return p if p.is_absolute() else ROOT / p


def verify_files(files):
    changed = [str(p) for p, h in files.items()
               if not project_path(p).is_file() or file_hash(project_path(p)) != h]
    if changed:
        raise ValueError(f'dependency/file mismatch: {changed[:8]}')


def task_id(condition, evaluation_seed, policy_seed):
    return f'{condition}_eval{evaluation_seed}_policy{policy_seed}'


def task_rows(config):
    return [dict(task_id=task_id(c['condition_id'], e, p), condition_id=c['condition_id'],
                 evaluation_seed=e, policy_seed=p)
            for c in config['conditions'] for e in config['evaluation_seeds']
            for p in config['policy_seeds']]


def load_context(config_path=DEFAULT_CONFIG):
    path = project_path(config_path).resolve()
    c = read_json(path)
    if (c['version'] != VERSION or c['policy_seeds'] != list(range(1, 6))
            or c['evaluation_seeds'] != list(range(860101, 860126))
            or c['pilot_seeds'] != [881001, 881002]
            or c['warmup_slots'] != 500 or c['scored_slots'] != 5000
            or c['device'] != 'cuda' or c['torch_threads'] != 4):
        raise ValueError('fixed approved deployment settings differ')
    decisions = read_json(DOC / 'design/decision_record.json')['approved_stage1']
    if c['conditions'] != decisions['conditions'] or len(c['conditions']) != 19:
        raise ValueError('conditions differ from approved 19-point design')
    if decisions['scored_slots'] != 5000 or decisions['evaluation_trace_count'] != 25:
        raise ValueError('per-episode clock/approved design mismatch')
    root = project_path(c['output_root']).resolve()
    if root != ROOT / 'results/revision_round2/r2_r02c01_r05c03_vt_pu_robustness_v1':
        raise ValueError('dedicated output root required')
    diagnostic = project_path(c['diagnostic_root'])
    formal_root = project_path(c['formal_root'])
    prep = read_json(diagnostic / 'prepared.json')
    formal = read_json(formal_root / 'resolved_protocol.json')
    if digest({k: v for k, v in prep.items() if k != 'signature'}) != prep['signature']:
        raise ValueError('diagnostic prepared signature differs')
    if read_json(diagnostic / 'diagnostic_frozen.json')['signature'] != prep['signature']:
        raise ValueError('diagnostic freeze differs')
    if not read_json(formal_root / 'verification.json')['passed']:
        raise ValueError('formal upstream not verified')
    verify_files(prep['source_hashes'])
    verify_files(prep['input_artifacts'])
    diagnostic_verification = read_json(diagnostic / 'verification.json')
    if not diagnostic_verification['passed'] or diagnostic_verification['signature'] != prep['signature']:
        raise ValueError('selected diagnosis not verified')
    protected_pointer = read_json(ROOT / 'revision_round2/review_comments/action_plans/r5c2/r5c2_v2_protection_current.json')
    verify_files(read_json(project_path(protected_pointer['snapshot']))['files'])
    policies = {}
    inputs = {str(diagnostic / n): file_hash(diagnostic / n)
              for n in ['prepared.json', 'diagnostic_frozen.json', 'verification.json']}
    inputs.update(prep['input_artifacts'])
    inputs[str(DOC / 'design/experiment_contract_draft.md')] = file_hash(DOC / 'design/experiment_contract_draft.md')
    inputs.update({str(formal_root / n): file_hash(formal_root / n)
                   for n in ['resolved_protocol.json', 'model_index.json', 'data/preprocessing.json']})
    for p in c['policy_seeds']:
        rp = diagnostic / 'training' / f'D_C00_p{p}_x1' / 'result.json'
        r = read_json(rp)
        task = r['task']
        cp = r['checkpoints'][-1]
        if (r['signature'] != prep['signature'] or r['train_slots'] != 30000
                or task != next(t for t in prep['tasks'] if t['task_id'] == f'D_C00_p{p}_x1')
                or cp['learning_step'] != 30000 or r['cqi_reference_mbps'] != prep['references']['raw_link_q95']
                or r['final_parameter_hash'] != cp['frozen_parameter_hash']):
            raise ValueError('selected D policy provenance mismatch')
        inputs[str(rp)] = file_hash(rp)
        if inputs[str(rp)] != diagnostic_verification['input_hashes'][str(rp)]:
            raise ValueError('D training result differs from verified diagnosis')
        replay = diagnostic / 'evaluation' / f'D_C00_p{p}_x1' / 'test_seen_step30000_E600100.json'
        inputs[str(replay)] = diagnostic_verification['input_hashes'][str(replay)]
        inputs[cp['path']] = cp['file_sha256']
        policies[p] = dict(task=task, checkpoint=cp, result_sha256=inputs[str(rp)])
    model = read_json(formal_root / 'model_index.json')['T00']
    for p in [Path(model['model_path']), Path(model['model_path']).with_suffix('.meta.json'),
              project_path(formal['entry']['prediction']['model_path']),
              project_path(formal['entry']['prediction']['model_path']).with_suffix('.meta.json')]:
        inputs[str(p)] = file_hash(p)
    verify_files(inputs)
    if (file_hash(model['model_path']) != model['model_sha256']
            or file_hash(Path(model['model_path']).with_suffix('.meta.json')) != model['meta_sha256']):
        raise ValueError('T00 model hash mismatch')
    new_sources = {str(path): file_hash(path)}
    for p in Path(__file__).parent.glob('*.py'):
        new_sources[str(p)] = file_hash(p)
    for name in ['scripts/vt_pu_robustness_v1.py', 'scripts/run_vt_pu_robustness_v1.ps1',
                 'scripts/monitor_vt_pu_robustness_v1.ps1', 'tests/test_vt_pu_robustness_v1.py']:
        p = ROOT / name
        new_sources[str(p)] = file_hash(p)
    identity = dict(config=c, decision=digest(decisions), sources={**prep['source_hashes'], **new_sources},
                    input_artifacts=inputs, diagnostic_signature=prep['signature'])
    return dict(config=c, root=root, formal=formal, formal_root=formal_root,
                diagnostic_root=diagnostic, prepared=prep, policies=policies, model=model,
                sources=identity['sources'], inputs=inputs, signature=digest(identity), identity=identity)


def verify_dependencies(ctx):
    verify_files(ctx['sources'])
    verify_files(ctx['inputs'])


def signed_write(path, ctx, data):
    payload = {**data, 'signature': ctx['signature']}
    payload.pop('content_hash', None)
    payload['content_hash'] = digest(payload)
    write_json(path, payload)
    return payload


def signed_read(path, ctx):
    data = read_json(path)
    if data['signature'] != ctx['signature'] or data['content_hash'] != digest(
            {k: v for k, v in data.items() if k != 'content_hash'}):
        raise ValueError(f'incompatible/corrupt completed artifact: {path}')
    return data


def progress(ctx, stage, status, **fields):
    write_json(ctx['root'] / 'progress.json', dict(stage=stage, status=status, pid=os.getpid(),
               updated=datetime.now().astimezone().isoformat(timespec='seconds'),
               signature=ctx['signature'], **fields))


@contextmanager
def execution_lock(root):
    import msvcrt
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'execution.lock').open('a+b') as f:
        f.seek(0)
        if not f.read(1):
            f.write(b'0'); f.flush()
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as e:
            raise RuntimeError('another writer is active in this output root') from e
        try:
            yield
        finally:
            f.seek(0); msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def write_tasks(ctx):
    path = ctx['root'] / 'tasks.csv'
    with path.open('w', encoding='utf-8', newline='') as f:
        rows = task_rows(ctx['config'])
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def require_frozen(ctx):
    frozen = signed_read(ctx['root'] / 'protocol_frozen.json', ctx)
    verify_files(frozen['gate_files'])
    verify_files(frozen['cache_files'])
    verify_dependencies(ctx)
    return frozen
