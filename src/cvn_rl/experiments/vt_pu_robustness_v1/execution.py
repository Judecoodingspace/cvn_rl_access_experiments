from __future__ import annotations

import hashlib
import time
from pathlib import Path
import numpy as np

from cvn_rl.simulation.revision_physics_spec import file_hash, read_json
from cvn_rl.experiments.r5c2_training_diagnostics.data import load_trace
from .protocol import (signed_read, signed_write, progress, verify_dependencies, verify_files,
                       write_tasks, task_rows, task_id, require_frozen)
from .policies import load_policy, state_hash
from .scenarios import ensure_view, load_view, world
from .guidance import load_predictor, ensure_guidance, configure_trace
from .environment import make_env
from .metrics import RobustMetrics


def runtime_metadata(ctx):
    import platform
    import torch
    return dict(device=ctx['config']['device'], torch=torch.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0), torch_threads=torch.get_num_threads(),
                python=platform.python_version(), numpy=np.__version__)


def condition_by_id(ctx, name):
    return next(c for c in ctx['config']['conditions'] if c['condition_id'] == name)


def evaluate_episode(ctx, agent, bundle, trace, diagnostics=False):
    started = time.perf_counter()
    warmup, scored = ctx['config']['warmup_slots'], ctx['config']['scored_slots']
    if bundle.slots != warmup + scored:
        raise ValueError('complete declared episode required')
    env = make_env(ctx, trace, bundle, warmup)
    obs, infos = env.reset()
    if obs.shape != (10, 77) or agent.input_dim != 77:
        raise ValueError('D observation dimensions differ')
    agent.reset_episode(); agent.set_eval_mode(True)
    before = state_hash(agent)
    counters = RobustMetrics(); carry = 0
    hashes = {k: hashlib.sha256() for k in ['actions', 'service', 'queue', 'reward', 'observations', 'masks']}
    for t in range(bundle.slots):
        if t == warmup:
            carry = sum(sum(pkt[1] < warmup for pkt in q) for q in env.queues)
        backlog = np.array([bool(q) for q in env.queues])
        actions = agent.select_actions(obs, infos)
        nxt, reward, _, record = env.step(actions)
        if diagnostics:
            for k, value in dict(actions=actions, service=record['served_bits'],
                                 queue=record['queue_lengths'], reward=reward, observations=obs,
                                 masks=np.stack([i['action_mask'] for i in infos])).items():
                hashes[k].update(np.ascontiguousarray(value).tobytes())
        if t >= warmup:
            counters.add(env, obs, infos, actions, reward, record, backlog)
        obs, infos = nxt, env.agent_infos()
    result = counters.metrics()
    carryout = sum(len(q) for q in env.queues)
    if result['generated_packets'] + carry != result['dropped_packets'] + result['completed_packets'] + carryout:
        raise AssertionError('packet ledger does not balance')
    if (state_hash(agent) != before or agent.env_steps != 0 or len(agent.replay)
            or getattr(agent, 'update_count', 0) != 0):
        raise AssertionError('frozen evaluation learned or mutated parameters')
    result.update(carry_in_packets=carry, carry_out_packets=carryout,
                  unfinished_scored_arrivals=result['generated_packets'] - result['dropped_packets']
                                            - result['completed_scored_arrivals'],
                  evaluation_parameters_frozen=True, frozen_parameter_hash=before,
                  exploration_epsilon=0., cqi_reference_mbps=ctx['prepared']['references']['raw_link_q95'],
                  dqi_reference_mbps=0.7980265021324158,
                  policy_input_cutoff='CQI=t-1; frozen DQI history200; theta history50',
                  wall_seconds=time.perf_counter() - started)
    if diagnostics:
        result['behavior_hashes'] = {k: h.hexdigest() for k, h in hashes.items()}
    return result


def compare_original_metrics(metrics, old):
    expected = {k for k, v in old.items() if isinstance(v, (int, float, list))
                and not isinstance(v, bool) and k not in ['wall_seconds', 'learning_step', 'eval_trace_seed']}
    if not {'goodput_mbps', 'plr', 'pu_interference_rate', 'action_counts', 'channel_attempt_counts',
            'carry_in_packets', 'carry_out_packets', 'reward_sum'} <= expected:
        raise AssertionError('original behavior schema incomplete')
    for k in sorted(expected):
        if k not in metrics:
            raise AssertionError(f'original metric not reproduced: {k}')
        if not np.allclose(metrics[k], old[k], rtol=1e-8, atol=1e-8):
            raise AssertionError(f'original D replay differs: {k}: {metrics[k]} vs {old[k]}')
    return sorted(expected)


def preflight(ctx):
    verify_dependencies(ctx)
    agents = {p: load_policy(ctx, p) for p in ctx['config']['policy_seeds']}
    item = next(x for x in ctx['prepared']['traces'] if x['trace_id'] == 'E600100')
    b, tr = load_trace(item)
    rows = []
    for p, agent in agents.items():
        progress(ctx, 'preflight', 'running', current=f'D_C00_p{p}_E600100', completed=len(rows), total=5)
        metrics = evaluate_episode(ctx, agent, b, tr, True)
        old = read_json(ctx['diagnostic_root'] / 'evaluation' / f'D_C00_p{p}_x1' /
                        'test_seen_step30000_E600100.json')
        compared = compare_original_metrics(metrics, old)
        # Repeat with reset: instrumentation and previous episodes must not leak runtime state.
        again = evaluate_episode(ctx, agent, b, tr, True)
        if again['behavior_hashes'] != metrics['behavior_hashes']:
            raise AssertionError('episode reset/replay not deterministic')
        rows.append(dict(policy_seed=p, compared_metric_count=len(compared), compared_fields=compared,
                         behavior_hashes=metrics['behavior_hashes'], frozen_parameter_hash=state_hash(agent),
                         expected_file=str(ctx['diagnostic_root'] / 'evaluation' / f'D_C00_p{p}_x1' /
                                           'test_seen_step30000_E600100.json')))
        print(f'preflight D Full seed{p}: {len(compared)} original metrics reproduced', flush=True)
    verify_dependencies(ctx)
    result = signed_write(ctx['root'] / 'preflight.json', ctx, dict(passed=True, rows=rows,
                          episodes=10, source_trace='E600100', rtol=1e-8, atol=1e-8,
                          runtime=runtime_metadata(ctx)))
    progress(ctx, 'preflight', 'completed', completed=5, total=5)
    return result


def scan_seed_collisions(ctx):
    candidates = set(ctx['config']['evaluation_seeds'] + ctx['config']['pilot_seeds'])
    old = set()
    paths = []
    for root in [ctx['formal_root'], ctx['diagnostic_root']]:
        for p in root.rglob('manifest.json'):
            data = read_json(p)
            if isinstance(data.get('seed'), int):
                old.add(data['seed'])
            paths.append(str(p))
    from .protocol import ROOT
    def visit(value):
        if isinstance(value, dict):
            for k, v in value.items():
                if 'seed' in k.lower():
                    visit_seed(v)
                else:
                    visit(v)
        elif isinstance(value, list):
            for v in value: visit(v)
    def visit_seed(value):
        if isinstance(value, int): old.add(value)
        elif isinstance(value, list):
            for v in value: visit_seed(v)
        elif isinstance(value, dict):
            for v in value.values(): visit_seed(v)
    for p in (ROOT / 'configs').rglob('*.json'):
        if p.name == Path('configs/r2_r02c01_r05c03_vt_pu_robustness_v1.json').name:
            continue
        visit(read_json(p)); paths.append(str(p))
    # Actual manifests in other revision roots, including newly prepared experiments.
    for p in (ROOT / 'results/revision_round2').rglob('*manifest*.json'):
        if p.is_relative_to(ctx['root']): continue
        data = read_json(p); visit(data)
        if isinstance(data.get('seed'), int): old.add(data['seed'])
        paths.append(str(p))
    overlap = sorted(candidates & old)
    if overlap:
        raise ValueError(f'evaluation/pilot seeds already used or reserved: {overlap}')
    return dict(candidates=sorted(candidates), inspected_files=len(set(paths)),
                searched_roots=['configs', 'all other revision manifest files', 'formal and diagnosis physical manifests'],
                overlaps=[], limitation='no assertion about external datasets outside this workspace')


def prepare(ctx, stage='formal', conditions=None, seeds=None):
    verify_dependencies(ctx)
    collision = scan_seed_collisions(ctx)
    conditions = ctx['config']['conditions'] if conditions is None else conditions
    seeds = ctx['config']['evaluation_seeds'] if seeds is None else seeds
    predictor = load_predictor(ctx)
    count = 0; timings = []; cache_files = {}
    for e in seeds:
        for speed in sorted({c['speed_kmh'] for c in conditions}):
            started = time.perf_counter()
            ensure_guidance(ctx, speed, e, predictor, stage)
            timings.append(dict(kind='reference_and_guidance', seed=e, speed_kmh=speed,
                                seconds=time.perf_counter()-started))
        for c in conditions:
            progress(ctx, f'prepare-{stage}', 'running', current=f'{c["condition_id"]}/eval{e}',
                     completed=count, total=len(conditions)*len(seeds))
            started = time.perf_counter()
            _, meta = ensure_view(ctx, c, e, stage)
            timings.append(dict(kind='world_and_view', seed=e, condition_id=c['condition_id'],
                                seconds=time.perf_counter()-started))
            cache_files.update(meta['files']); count += 1
    folder = ctx['root'] / stage
    for name in ['truth', 'views', 'guidance']:
        for p in (folder / name).rglob('*'):
            if p.is_file() and '.partial' not in p.name:
                cache_files[str(p)] = file_hash(p)
    result = signed_write(folder / 'prepared.json', ctx, dict(passed=True, stage=stage,
                          condition_ids=[c['condition_id'] for c in conditions], evaluation_seeds=seeds,
                          expected_views=len(conditions)*len(seeds), completed_views=count,
                          cache_files=cache_files, timings=timings, seed_collision_check=collision))
    verify_dependencies(ctx)
    progress(ctx, f'prepare-{stage}', 'completed', completed=count, total=count)
    return result


def pilot(ctx):
    names = ['reference_60', 'joint_margin_4', 'high120_reference', 'high120_joint_margin_4']
    conditions = [condition_by_id(ctx, n) for n in names]
    # One independent trace per speed; no use of formal test pool for timing.
    prepared_rows = []
    for speed, seed in zip([60, 120], ctx['config']['pilot_seeds']):
        prepared_rows.append(prepare(ctx, 'pilot', [c for c in conditions if c['speed_kmh']==speed], [seed]))
    agents = {p: load_policy(ctx, p) for p in [1, 5]}
    rows = []
    for speed, seed in zip([60, 120], ctx['config']['pilot_seeds']):
        for c in [x for x in conditions if x['speed_kmh']==speed]:
            b = load_view(ctx, c, seed, 'pilot')
            tr = configure_trace(ctx, b, speed, seed, 'pilot')
            for p, a in agents.items():
                progress(ctx, 'pilot', 'running', current=task_id(c['condition_id'],seed,p),
                         completed=len(rows), total=8)
                metric = evaluate_episode(ctx, a, b, tr)
                signed_write(ctx['root'] / 'pilot/episodes' / f'{task_id(c["condition_id"],seed,p)}.json',
                             ctx, dict(**metric, policy_seed=p, condition_id=c['condition_id'],
                                       evaluation_seed=seed, research_evidence=False))
                rows.append(dict(policy_seed=p, condition_id=c['condition_id'], evaluation_seed=seed,
                                 evaluation_seconds=metric['wall_seconds']))
    seconds = float(np.mean([r['evaluation_seconds'] for r in rows]))
    preparation_seconds = sum(t['seconds'] for x in prepared_rows for t in x['timings'])
    forecast = dict(evaluation_seconds=seconds*2375,
                    preparation_seconds_linear_upper_estimate=preparation_seconds/4*475,
                    note='pilot extrapolation; generating/reference caching partly shared; loading/hash/report overhead additional')
    forecast['estimated_total_hours_before_report'] = (
        forecast['evaluation_seconds'] + forecast['preparation_seconds_linear_upper_estimate'])/3600
    result = signed_write(ctx['root'] / 'pilot.json', ctx, dict(passed=True, research_evidence=False,
                          episodes=8, rows=rows, mean_episode_seconds=seconds,
                          preparation_wall_seconds=preparation_seconds, forecast=forecast,
                          runtime=runtime_metadata(ctx),
                          episode_seconds_range=[min(r['evaluation_seconds'] for r in rows),
                                                 max(r['evaluation_seconds'] for r in rows)]))
    verify_dependencies(ctx); progress(ctx, 'pilot', 'completed', completed=8, total=8)
    return result


def freeze(ctx):
    preflight = signed_read(ctx['root'] / 'preflight.json', ctx)
    pilot_result = signed_read(ctx['root'] / 'pilot.json', ctx)
    tests = signed_read(ctx['root'] / 'validation.json', ctx)
    data = signed_read(ctx['root'] / 'formal/prepared.json', ctx)
    if (not all(x['passed'] for x in [preflight,pilot_result,tests,data])
            or data['completed_views'] != 475 or data['evaluation_seeds'] != ctx['config']['evaluation_seeds']
            or data['condition_ids'] != [c['condition_id'] for c in ctx['config']['conditions']]):
        raise ValueError('full formal data, behavior tests, preflight and pilot required')
    verify_files(data['cache_files']); verify_dependencies(ctx)
    write_tasks(ctx)
    path = ctx['root'] / 'protocol_frozen.json'
    payload = dict(task_count=2375, policy_training_performed=False,
                   gate_files={str(ctx['root']/n):file_hash(ctx['root']/n)
                               for n in ['preflight.json','pilot.json','validation.json','formal/prepared.json','tasks.csv']},
                   cache_files=data['cache_files'], input_artifacts=ctx['inputs'],
                   source_files=ctx['sources'], forecast=pilot_result['forecast'])
    if path.exists():
        old = signed_read(path, ctx)
        if old != {**payload, 'signature':ctx['signature'], 'content_hash':old['content_hash']}:
            raise ValueError('existing scientific freeze cannot be replaced')
        return old
    return signed_write(path, ctx, payload)


def evaluate(ctx, selected_task_ids=None):
    require_frozen(ctx)
    tasks = task_rows(ctx['config'])
    if selected_task_ids is not None:
        known = {t['task_id'] for t in tasks}
        if not set(selected_task_ids) <= known: raise ValueError('unknown task IDs')
        tasks = [t for t in tasks if t['task_id'] in selected_task_ids]
    agents = {p:load_policy(ctx,p) for p in ctx['config']['policy_seeds']}
    start=time.perf_counter(); done=0; elapsed=[]; loaded=None; current_case=None
    for task in tasks:
        path=ctx['root']/'episodes'/f'{task["task_id"]}.json'
        if path.exists():
            row=signed_read(path,ctx)
            if row['task']!=task or not row['evaluation_parameters_frozen']:
                raise ValueError('completed episode belongs to another task')
            done+=1; continue
        c=condition_by_id(ctx,task['condition_id']); seed=task['evaluation_seed']
        key=(task['condition_id'],seed)
        if key!=current_case:
            b=load_view(ctx,c,seed);tr=configure_trace(ctx,b,c['speed_kmh'],seed)
            loaded=(b,tr);current_case=key
        progress(ctx,'evaluate','running',current=task['task_id'],completed=done,total=len(tasks),
                 eta_seconds=float(np.mean(elapsed))*(len(tasks)-done) if elapsed else None)
        result=evaluate_episode(ctx,agents[task['policy_seed']],*loaded)
        case=ctx['root']/'formal/views'/c['condition_id']/f'eval{seed}'/'case.json'
        guidance=ctx['root']/'formal/guidance'/f'speed{c["speed_kmh"]}'/f'eval{seed}'/'case.json'
        signed_write(path,ctx,dict(**result,task=task,research_evidence=True,
                                  case_manifest_sha256=file_hash(case), guidance_manifest_sha256=file_hash(guidance),
                                  runtime=runtime_metadata(ctx),
                                  policy_file_sha256=ctx['policies'][task['policy_seed']]['checkpoint']['file_sha256']))
        elapsed.append(result['wall_seconds']);done+=1
        print(f'evaluation {done}/{len(tasks)} {task["task_id"]} {result["wall_seconds"]:.2f}s',flush=True)
    verify_dependencies(ctx)
    progress(ctx,'evaluate','completed',completed=done,total=len(tasks),wall_seconds=time.perf_counter()-start)
    return dict(completed=done,total=len(tasks))
