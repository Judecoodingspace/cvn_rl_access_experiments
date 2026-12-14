"""Formal matched comparison: source freeze, bounded artifacts and manual run."""
from __future__ import annotations

import gc
import hashlib
import json
import platform
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import psutil
import torch

from cvn_rl.experiments.dyna_esn_v1 import engine as base
from cvn_rl.experiments.dyna_esn_v3 import engine as parent
from cvn_rl.simulation.multi_env import MultiVehicleAccessEnv
from .agents import Controller
from . import checkpoint
from .evaluation import inference_cost, score, stability

ROOT = base.ROOT
CONFIG = ROOT / 'configs/r2c3_dyna_esn_formal_matched_v4.json'
DESIGN = ROOT / 'revision_round2/review_comments/action_plans/r2c3_dyna_esn/design'
METHODS = ['dyna_esn_B', 'proposed_esn_ddqn', 'ddqn_no_esn']
METRICS = ['per_vt_goodput_mbps', 'plr', 'pu_access_violation_rate', 'pu_active_violation_rate',
           'contention_loss_rate', 'request_channel_top1_fraction']


def context():
    cfg = base.read_json(CONFIG)
    old = parent.context()
    parent.verify(old, ROOT / old['config']['preflight_root'])
    audit = base.read_json(ROOT / cfg['parent_audit'])
    if old['signature'] != cfg['parent_signature'] or not audit['passed'] or audit['signature'] != old['signature']:
        raise ValueError('parent source/audit mismatch')
    for name, expected in audit['input_hashes'].items():
        if base.sha(ROOT / name) != expected:
            raise ValueError('protected v3 run file changed: ' + name)
    if (cfg['methods'] != METHODS or cfg['dyna_variant'] != 'readout_free'
            or cfg['training_seeds'] != [41, 43, 47, 53, 59] or cfg['training_slots'] != 30000
            or cfg['validation_at'] != [0, 10000, 15000, 20000, 25000, 30000]
            or set(cfg['validation_seeds']) & set(cfg['final_seeds'])):
        raise ValueError('unregistered formal protocol')
    paths = [CONFIG, DESIGN / 'formal_adaptation_spec_review_20261018.md',
        DESIGN / 'experiment_contract_v4_formal_20261018.md', DESIGN / 'implementation_plan_v4_formal_20261018.md',
        ROOT / 'scripts/dyna_esn_formal_matched_v4.py', ROOT / 'tests/test_dyna_esn_v4.py',
        ROOT / 'revision_round2/rawpaper/Dyna-ESN_Efficient_Deep_Reinforcement_Learning_for_Partially_Observable_Dynamic_Spectrum_Access.pdf',
        ROOT / 'src/cvn_rl/agents/shared_multi.py', ROOT / 'src/cvn_rl/agents/torch_agents.py',
        ROOT / 'src/cvn_rl/agents/base.py', ROOT / 'src/cvn_rl/agents/fixed.py']
    paths += sorted(Path(__file__).parent.glob('*.py'))
    sources = {**old['sources'], **audit['input_hashes'],
        **{p.relative_to(ROOT).as_posix():base.sha(p) for p in paths}}
    signature = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    runtime = dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                   cpu=platform.processor(), device='cpu', torch_threads=torch.get_num_threads())
    return dict(config=cfg, settings=old['settings'], cases=old['cases'], sources=sources,
                signature=signature, runtime=runtime)


def validate_roots(ctx, root, pf):
    parent.validate_output_roots(ctx, root, pf)
    for target in (Path(root).resolve(), Path(pf).resolve()):
        for name in ('result_root', 'preflight_root'):
            protected = (ROOT / base.read_json(parent.CONFIG)[name]).resolve()
            if target == protected or target in protected.parents or protected in target.parents:
                raise ValueError('output overlaps protected v3 artifacts')
    a, b = Path(root).resolve(), Path(pf).resolve()
    if a == b or a in b.parents or b in a.parents:
        raise ValueError('run and preflight outputs overlap')


def verify(ctx, pf):
    result = base.read_json(pf / 'preflight_passed.json')
    if not result['passed'] or result['signature'] != ctx['signature'] or result['sources'] != ctx['sources']:
        raise ValueError('missing/failed preflight or frozen source drift')
    if result['runtime'] != ctx['runtime']:
        raise ValueError('runtime differs from release preflight')
    return result


def check_budget(ctx, root, rss):
    resources = ctx['config']['resources']
    if rss.peak / 2**20 > resources['maximum_rss_mib']:
        raise MemoryError('RSS budget exceeded')
    if base._tree_size(root) / 2**20 > resources['maximum_run_disk_mib']:
        raise OSError('run disk budget exceeded')


def collect_block(env, agent, slots):
    obs, infos = env._observations(), env.agent_infos()
    for _ in range(slots):
        actions = agent.select_actions(obs, infos)
        if any(not info['action_mask'][action] for info,action in zip(infos, actions)):
            raise AssertionError('invalid training action')
        obs, rewards, done, _record = env.step(actions)
        infos = env.agent_infos()
        agent.observe(actions, rewards, obs, done, infos)
    return agent.train_block()


def task_name(scenario, seed, method):
    return f'{scenario}__seed{seed}__{method}'


def state_for(agent, env, ctx, name, elapsed, pending):
    return dict(signature=ctx['signature'], task=name, agent=agent,
        environment={k:v for k,v in vars(env).items() if k not in ('trace', 'config')},
        trace_hash=env.trace.trace_hash(), training_seconds=elapsed, pending_blocks=pending)


def commit_blocks(directory, state):
    for row in state['pending_blocks']:
        path = directory / 'blocks' / f'{row["block"]:03d}.json'
        if path.exists() and base.read_json(path) != row:
            raise ValueError('committed block ledger changed')
        if not path.exists():
            base.write_json(path, row)


def ensure_evaluation(ctx, directory, agent, case, phase):
    cfg = ctx['config']
    path = directory / (f'validation_{agent.env_steps:05d}.json' if phase == 'validation' else 'final_evaluation.json')
    expected = agent.parameter_hash()
    if path.exists():
        saved = base.read_json(path)
        if saved['signature'] != ctx['signature'] or saved['parameter_hash'] != expected or saved['joint_slots'] != agent.env_steps:
            raise ValueError('evaluation checkpoint/source mismatch')
        return saved
    started = time.perf_counter()
    prefix = 'validation' if phase == 'validation' else 'final'
    result = score(agent, case, cfg[prefix + '_seeds'], cfg[prefix + '_warmup'], cfg[prefix + '_scored'],
                   'v4_' + prefix + '_independent')
    result.update(signature=ctx['signature'], joint_slots=agent.env_steps, phase=phase,
                  evaluation_seconds=time.perf_counter() - started)
    base.write_json(path, result)
    return result


def train_task(ctx, root, scenario, case, seed, method, progress=None, budget=None):
    cfg, signature = ctx['config'], ctx['signature']
    name = task_name(scenario, seed, method)
    directory = root / 'tasks' / name
    directory.mkdir(parents=True, exist_ok=True)
    complete = directory / 'complete.json'
    active = directory / 'active.pkl.gz'
    if complete.exists():
        saved = base.read_json(complete)
        if saved['signature'] != signature or saved['task'] != name:
            raise ValueError('completed task identity changed')
        final_path = directory / 'final_policy.pkl.gz'
        if base.sha(final_path) != saved['final_policy_sha256']:
            raise ValueError('completed policy digest changed')
        for relative, digest in saved['artifact_hashes'].items():
            if base.sha(directory / relative) != digest:
                raise ValueError('completed scientific artifact changed/missing: ' + relative)
        active.unlink(missing_ok=True)  # Recovery after interruption just after complete commit.
        return saved
    trace = base.trace(case, seed, cfg['training_slots'], cfg['training_split'])
    env = MultiVehicleAccessEnv(trace, case)
    env.reset()
    if active.exists():
        restored = checkpoint.load(active, signature, name, trace.trace_hash(), require_resume=True)
        agent, elapsed = restored['agent'], restored['training_seconds']
        env.__dict__.update(restored['environment'])
        commit_blocks(directory, restored)
    else:
        agent, elapsed = Controller(method, env, seed, ctx['settings']), 0.
    pending = []
    while True:
        if agent.env_steps in cfg['validation_at']:
            if progress:
                progress(dict(stage='validation', task=name, joint_slots=agent.env_steps))
            ensure_evaluation(ctx, directory, agent, case, 'validation')
        if env.t == trace.slots:
            break
        tick = time.perf_counter()
        row = collect_block(env, agent, min(cfg['block_slots'], trace.slots - env.t))
        elapsed += time.perf_counter() - tick
        if agent.env_steps != env.t:
            raise AssertionError('controller/environment timing differs')
        row.update(block=env.t // cfg['block_slots'], joint_slots=env.t,
                   parameter_hash=agent.parameter_hash(), cumulative_training_seconds=elapsed)
        pending.append(row)
        if env.t % cfg['checkpoint_slots'] == 0 or env.t == trace.slots:
            state = state_for(agent, env, ctx, name, elapsed, pending)
            checkpoint.save(active, state)
            commit_blocks(directory, state)
            pending = []
        if progress:
            progress(dict(stage='train', task=name, joint_slots=env.t,
                          block=env.t // cfg['block_slots'], total_blocks=cfg['training_slots'] // cfg['block_slots'],
                          task_training_seconds=elapsed))
        if budget:
            budget()
    if progress:
        progress(dict(stage='final_evaluation', task=name, joint_slots=env.t))
    final = ensure_evaluation(ctx, directory, agent, case, 'final')
    cost_path = directory / 'inference_cost.json'
    if cost_path.exists():
        cost = base.read_json(cost_path)
        if cost['signature'] != signature or cost['parameter_hash'] != agent.parameter_hash():
            raise ValueError('cost identity mismatch')
    else:
        cost = inference_cost(agent, env, cfg['inference_repetitions'])
        cost.update(signature=signature, parameter_hash=agent.parameter_hash())
        base.write_json(cost_path, cost)
    validation = [base.read_json(directory / f'validation_{p:05d}.json') for p in cfg['validation_at']]
    stable = stability(validation, cfg['stability'])
    final_policy = directory / 'final_policy.pkl.gz'
    checkpoint.save(final_policy, state_for(agent, env, ctx, name, elapsed, []), compact=True)
    compact = checkpoint.load(final_policy, signature, name, trace.trace_hash())
    if compact['agent'].parameter_hash() != agent.parameter_hash() or compact['resume_eligible']:
        raise AssertionError('compact final policy changed parameters or is marked resumable')
    diag = (agent.policy.last_block_diagnostics if agent.is_dyna else
            base.read_json(directory / 'blocks' / f'{env.t // cfg["block_slots"]:03d}.json'))
    result = dict(signature=signature, task=name, scenario=scenario, training_seed=seed, method=method,
        training_joint_slots=agent.env_steps, unique_real_vt_transitions=agent.env_steps * agent.n,
        training_seconds=elapsed, train_trace_hash=trace.trace_hash(),
        final_parameter_hash=agent.parameter_hash(), final_policy_sha256=base.sha(final_policy),
        final_metrics=final['metrics'], efficiency=cost, stability=stable,
        learning_diagnostics=diag, **{k:v for k,v in agent.description().items() if k != 'method'})
    # Expanded epoch ledgers are not present in the locked B diagnostics.
    artifacts = [p for p in directory.rglob('*.json') if p.name != 'complete.json']
    result['artifact_hashes'] = {p.relative_to(directory).as_posix():base.sha(p) for p in artifacts}
    base.write_json(complete, result)
    active.unlink(missing_ok=True)
    if budget:
        budget()
    return result


def summarize(ctx, root):
    finals, curves, efficiency, stability_rows = [], [], [], []
    for path in sorted((root / 'tasks').glob('*/complete.json')):
        result = base.read_json(path)
        identity = {key:result[key] for key in ('scenario', 'training_seed', 'method')}
        finals.append(dict(**identity, **result['final_metrics'], training_seconds=result['training_seconds']))
        efficiency.append(dict(**identity, backend=result['backend'], training_seconds=result['training_seconds'],
            q_trainable=result['q_trainable'], model_trainable=result['model_trainable'],
            decision_p50_ms=result['efficiency']['local_decision']['p50_ms'],
            decision_p95_ms=result['efficiency']['local_decision']['p95_ms'],
            **{k:result['learning_diagnostics'].get(k) for k in (
                'q_gradient_updates', 'model_gradient_updates', 'model_generated_total', 'model_accepted_total', 'synthetic_presentations')}))
        stability_rows.append(dict(**identity, **result['stability']))
        for p in sorted(path.parent.glob('validation_*.json')):
            row = base.read_json(p)
            curves.append(dict(**identity, joint_slots=row['joint_slots'], **row['metrics']))
    endpoints, deltas = [], []
    for scenario, _case in ctx['cases']:
        for method in METHODS:
            group = [r for r in finals if r['scenario'] == scenario and r['method'] == method]
            if not group:
                continue
            row = dict(scenario=scenario, method=method, training_seeds=len(group),
                       uncertainty='sample SD across independent training seeds')
            for metric in METRICS:
                row[metric + '_mean'] = float(np.mean([r[metric] for r in group]))
                row[metric + '_sd'] = float(np.std([r[metric] for r in group], ddof=1)) if len(group) > 1 else None
            endpoints.append(row)
        for seed in ctx['config']['training_seeds']:
            lookup = {r['method']:r for r in finals if r['scenario'] == scenario and r['training_seed'] == seed}
            for reference in METHODS[1:]:
                if 'dyna_esn_B' in lookup and reference in lookup:
                    deltas.append(dict(scenario=scenario, training_seed=seed, comparison='dyna_esn_B-minus-' + reference,
                        **{metric + '_delta':lookup['dyna_esn_B'][metric] - lookup[reference][metric] for metric in METRICS}))
    for name, rows in [('per_seed', finals), ('learning_curve', curves), ('endpoints', endpoints),
                       ('paired_deltas', deltas), ('efficiency', efficiency), ('stability', stability_rows)]:
        base.write_csv(root / 'tables' / (name + '.csv'), rows)
    return finals


def run(ctx, root, pf):
    verify(ctx, pf)
    base.resource_check(ctx)
    identity = root / 'run_identity.json'
    if identity.exists() and base.read_json(identity)['signature'] != ctx['signature']:
        raise ValueError('existing formal run source mismatch')
    base.write_json(identity, {key:ctx[key] for key in ('signature', 'sources', 'runtime', 'config', 'settings')})
    started, completed, total = time.perf_counter(), 0, len(ctx['cases']) * len(ctx['config']['training_seeds']) * len(METHODS)
    with base.RSSSampler(ctx['config']['resources']['rss_sample_seconds']) as rss:
        for scenario, case in ctx['cases']:
            for seed in ctx['config']['training_seeds']:
                for method in METHODS:
                    if context()['signature'] != ctx['signature']:
                        raise ValueError('source drift during formal run')
                    def progress(row):
                        base.write_json(root / 'progress.json', dict(state='running', completed_tasks=completed,
                            total_tasks=total, signature=ctx['signature'], **row))
                    result = train_task(ctx, root, scenario, case, seed, method, progress,
                                        lambda:check_budget(ctx, root, rss))
                    completed += 1
                    summarize(ctx, root)
                    print(f'[v4] complete {completed}/{total}: {result["task"]}; '
                          f'Gvt={result["final_metrics"]["per_vt_goodput_mbps"]:.3f}; '
                          f'stability={result["stability"]["status"]}', flush=True)
                    del result
                    gc.collect()
        check_budget(ctx, root, rss)
    rows = summarize(ctx, root)
    if len(rows) != total or context()['signature'] != ctx['signature']:
        raise AssertionError('formal completion matrix/source mismatch')
    stable = [r for p in (root / 'tasks').glob('*/complete.json') if not (r := base.read_json(p))['stability']['stable']]
    result = dict(passed=True, signature=ctx['signature'], completed_tasks=completed, total_tasks=total,
        source_and_matching_checks_passed=True, unstable_tasks=len(stable),
        convergence_certified=False, direct_historical_append_certified=False,
        sampled_process_rss_peak_mib=rss.peak / 2**20, disk_mib=base._tree_size(root) / 2**20,
        invocation_wall_seconds=time.perf_counter() - started)
    base.write_json(root / 'completion.json', result)
    base.write_json(root / 'progress.json', dict(stage='complete', state='complete', **result))
    return result


def preflight(ctx, root):
    base.resource_check(ctx)
    work = root / 'pytest_work'
    if work.exists() or ROOT not in work.resolve().parents or root.resolve() not in work.resolve().parents:
        raise ValueError('pytest work directory must be fresh and inside this preflight')
    test_args = ['-q', '-p', 'no:cacheprovider',
        '-o', 'faulthandler_timeout=30', '--basetemp', str(work),
        'tests/test_dyna_esn_v1.py', 'tests/test_dyna_esn_v2.py', 'tests/test_dyna_esn_v3.py', 'tests/test_dyna_esn_v4.py']
    launcher = ('import faulthandler,sys; faulthandler.dump_traceback_later(30,repeat=True); '
                'import pytest; code=pytest.main(sys.argv[1:]); '
                'faulthandler.cancel_dump_traceback_later(); raise SystemExit(code)')
    command = [sys.executable, '-c', launcher, *test_args]
    with (root / 'tests.log').open('w', encoding='utf-8') as stream:
        tested = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=240)
    if tested.returncode:
        raise AssertionError('test suite failed; see preflight tests.log')
    cfg, probes = ctx['config']['preflight'], []
    with base.RSSSampler(ctx['config']['resources']['rss_sample_seconds']) as rss:
        for scenario, case in ctx['cases']:
            tr = base.trace(case, cfg['seed'], cfg['training_slots'], 'v4_release_preflight')
            for method in METHODS:
                env = MultiVehicleAccessEnv(tr, case)
                env.reset()
                agent = Controller(method, env, cfg['seed'], ctx['settings'])
                initial = agent.parameter_hash()
                tick = time.perf_counter()
                diag = collect_block(env, agent, cfg['training_slots'])
                seconds = time.perf_counter() - tick
                if initial == agent.parameter_hash() or agent.env_steps != cfg['training_slots'] or not diag['q_gradient_updates']:
                    raise AssertionError('preflight failed to update a real policy')
                if agent.is_dyna and (diag['output_projections'] or diag['model_gradient_updates'] != 2000):
                    raise AssertionError('locked Dyna B update protocol changed')
                name = scenario + '__' + method
                state = state_for(agent, env, ctx, name, seconds, [])
                saved = root / (name + '.pkl.gz')
                checkpoint.save(saved, state)
                restored = checkpoint.load(saved, ctx['signature'], name, tr.trace_hash(), True)
                if restored['agent'].runtime_hash() != agent.runtime_hash():
                    raise AssertionError('full checkpoint runtime roundtrip failed')
                tick = time.perf_counter()
                measured = score(agent, case, [cfg['evaluation_seed']], cfg['evaluation_warmup'],
                                  cfg['evaluation_scored'], 'v4_release_eval')
                evaluation_seconds = time.perf_counter() - tick
                cost = inference_cost(agent, env, cfg['inference_repetitions'])
                upper = checkpoint.storage_upper_bound(agent)
                if upper.get('full_run_disk_upper_mib', 0) > ctx['config']['resources']['maximum_run_disk_mib']:
                    raise OSError('full replay storage bound exceeds configured disk budget')
                record = dict(scenario=scenario, method=method, real_training_seconds=seconds,
                    evaluation_seconds=evaluation_seconds, training_slots=cfg['training_slots'],
                    train_trace_hash=tr.trace_hash(),
                    evaluation_trace_hashes=[r['trace_hash'] for r in measured['episodes']],
                    metrics=measured['metrics'], diagnostics=diag, cost=cost, storage_bound=upper,
                    full_checkpoint_roundtrip=True)
                base.write_json(root / (name + '_probe.json'), record)
                probes.append(record)
                check_budget(ctx, root, rss)
                print(f'[v4 preflight] {name}: train={seconds:.2f}s, eval={evaluation_seconds:.2f}s', flush=True)
                del restored, agent, env, state
                gc.collect()
    for scenario, _case in ctx['cases']:
        group = [r for r in probes if r['scenario'] == scenario]
        if (len({r['train_trace_hash'] for r in group}) != 1
                or len({tuple(r['evaluation_trace_hashes']) for r in group}) != 1):
            raise AssertionError('reference/Dyna common exogenous trace mismatch')
    # Results are conservative linear extrapolations, not wall-clock guarantees.
    training_estimate = sum(r['real_training_seconds'] * 30000 / cfg['training_slots'] * 5 for r in probes)
    evaluation_estimate = sum(r['evaluation_seconds'] / cfg['evaluation_scored'] * (6 * 2 * 1500 + 5 * 5000) * 5 for r in probes)
    if context()['signature'] != ctx['signature']:
        raise ValueError('source drift during preflight')
    result = dict(passed=True, signature=ctx['signature'], sources=ctx['sources'], runtime=ctx['runtime'],
        methods=METHODS, real_training_tasks=6, planned_formal_tasks=30, complete_training_started=False,
        sampled_process_rss_peak_mib=rss.peak / 2**20, disk_mib=base._tree_size(root) / 2**20,
        projected_training_seconds=training_estimate, projected_evaluation_seconds=evaluation_estimate,
        projected_run_disk_upper_mib=max(r['storage_bound'].get('full_run_disk_upper_mib', 0) for r in probes),
        direct_historical_append_certified=False, probes=probes)
    base.write_json(root / 'preflight_passed.json', result)
    base.write_json(root / 'progress.json', dict(stage='preflight', state='complete', signature=ctx['signature']))
    return result
