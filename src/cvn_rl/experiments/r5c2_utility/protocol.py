from pathlib import Path
import os
from cvn_rl.experiments.r5c2_v2.protocol import ROOT, read_json, write_json, file_hash, digest, project_path, array_hash
from cvn_rl.experiments.r5c2_training_diagnostics import protocol as old

DEFAULT_CONFIG = 'configs/r2_r05c02_dqi_utility_gate_v1.json'
DOCS = 'revision_round2/review_comments/action_plans/r5c2/diagnostics/dqi_utility'
signed_read, signed_write, verify_files = old.signed_read, old.signed_write, old.verify_files
execution_lock = old.execution_lock


def tasks(config):
    return [dict(task_id=f'{g}_s{s}', group=g, policy_seed=s) for g in 'PFNO' for s in config['policy_seeds']]


def load_context(path=DEFAULT_CONFIG, prepared=True, frozen=False):
    path = project_path(path).resolve(); c = read_json(path)
    expected = dict(version='r5c2_dqi_utility_gate_v1', policy_seeds=[1,2,3,4,5],
        train_seeds=list(range(710101,710107)), pilot_validation_seed=820101,
        evaluation_seeds=list(range(830101,830126)), train_slots=30000, episode_slots=5000,
        future_slots=100, evaluation_warmup_slots=500, evaluation_scored_slots=5000,
        checkpoint_every=5000, log_every=1000, device='cuda', torch_threads=4,
        bootstrap_draws=10000, bootstrap_seed=20261012)
    for k,v in expected.items():
        if c[k] != v: raise ValueError(f'fixed utility design mismatch: {k}')
    diag = old.load_context(c['diagnosis_config'], require_frozen=True)
    root = project_path(c['output_root']).resolve()
    if not root.is_relative_to(ROOT/'results/revision_round2') or root == diag['root'] or root.is_relative_to(diag['root']):
        raise ValueError('independent utility output required')
    sources = dict(diag['sources'])
    own = list(Path(__file__).parent.glob('*.py'))
    own += [ROOT/n for n in [str(path.relative_to(ROOT)),
        'scripts/r5c2_dqi_utility_v1.py','scripts/run_r5c2_dqi_utility_v1.ps1',
        'scripts/monitor_r5c2_dqi_utility_v1.ps1','tests/test_r5c2_utility.py',
        f'{DOCS}/contract.md',f'{DOCS}/implementation_plan.md']]
    for p in own: sources[p.relative_to(ROOT).as_posix()] = file_hash(p)
    ctx = dict(config=c, root=root, diagnosis=diag, formal=diag['formal'], sources=sources, tasks=tasks(c))
    if prepared:
        prep = read_json(root/'prepared.json')
        if prep['config'] != c or prep['source_hashes'] != sources: raise ValueError('prepared source/config changed; do not re-sign a frozen bundle')
        if prep['signature'] != digest({k:v for k,v in prep.items() if k!='signature'}): raise ValueError('prepared manifest corrupted')
        ctx['prepared'] = prep
    if frozen:
        f = read_json(root/'utility_frozen.json')
        if f['signature'] != ctx['prepared']['signature']: raise ValueError('matching utility freeze required')
        verify_files(f['gate_files'])
    return ctx


def verify(ctx, data=False):
    verify_files(ctx['sources'])
    if 'prepared' in ctx:
        verify_files(ctx['prepared']['input_artifacts'])
        if data: verify_files(ctx['prepared']['cache_artifacts'])


def progress(ctx, stage, status, **extra):
    write_json(ctx['root']/'progress.json',dict(stage=stage,status=status,pid=os.getpid(),
        updated=old.timestamp(),signature=ctx.get('prepared',{}).get('signature'),**extra))


def observation_identity(ctx, group):
    return digest(dict(group=group,definition=ctx['prepared']['observation_definition'],
                       references=ctx['prepared']['references']))


def status(ctx):
    root=ctx['root']
    return dict(prepared=(root/'prepared.json').exists(),frozen=(root/'utility_frozen.json').exists(),
        training_completed=len(list((root/'training').glob('*/result.json'))),training_total=10,
        evaluation_episodes_completed=len(list((root/'evaluation').glob('*/*_eval*.json'))),evaluation_episodes_total=500,
        progress=read_json(root/'progress.json') if (root/'progress.json').exists() else None,
        forecast=read_json(root/'pilot.json').get('forecast') if (root/'pilot.json').exists() else None)
