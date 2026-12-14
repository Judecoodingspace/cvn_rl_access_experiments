from __future__ import annotations

import csv
import os
import time
from pathlib import Path

import numpy as np
import torch

from cvn_rl.agents.shared_multi import create_shared_agent, _torch_module_hash
from cvn_rl.experiments.r5c2_v2.environment import PhysicalAccessEnv, environment_config
from cvn_rl.experiments.r5c2_v2.protocol import array_hash, digest, file_hash, read_json, write_json
from .data import load_trace, observation_identity, reference, trace_item, training_items
from .instrumentation import Behavior, DiagnosticAgent
from .protocol import progress, signed_read, signed_write, verify_dependencies


def state_hash(agent):
    return digest(dict(q=agent.parameter_hash(), target=_torch_module_hash(agent.target_net, 'target'),
                       reservoir=array_hash(dict(win=agent.win, wres=agent.wres))))


def new_agent(ctx, seed, instrument=False):
    e = ctx['formal']['entry']
    os.environ['CVN_RL_DEVICE'] = ctx['config']['device']
    torch.set_num_threads(ctx['config']['torch_threads'])
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; fixed runtime cannot silently change device')
    if instrument:
        return DiagnosticAgent(e['agent'], 10, 10, seed, **e['agent_settings'])
    return create_shared_agent(e['agent'], 10, 10, seed, e['agent_settings'])


def save_checkpoint(ctx, task, agent, path):
    payload = dict(q_state=agent.q_net.state_dict(), target_state=agent.target_net.state_dict(),
                   win=agent.win, wres=agent.wres, settings=ctx['formal']['entry']['agent_settings'],
                   input_dim=agent.input_dim, task=task, learning_step=agent.env_steps,
                   signature=ctx['prepared']['signature'], observation_hash=observation_identity(ctx, task),
                   cqi_reference_mbps=reference(ctx, task), frozen_parameter_hash=state_hash(agent))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.partial.pt')
    torch.save(payload, temporary)
    temporary.replace(path)
    return dict(path=str(path), file_sha256=file_hash(path), learning_step=agent.env_steps,
                frozen_parameter_hash=payload['frozen_parameter_hash'])


def load_checkpoint(ctx, task, path, expected_hash=None, original=False):
    if expected_hash and file_hash(path) != expected_hash:
        raise ValueError('checkpoint hash changed')
    payload = torch.load(path, map_location='cpu', weights_only=False)
    if payload['settings'] != ctx['formal']['entry']['agent_settings']:
        raise ValueError('checkpoint backbone settings mismatch')
    if not original:
        if (payload['signature'] != ctx['prepared']['signature'] or payload['task'] != task
                or payload['observation_hash'] != observation_identity(ctx, task)
                or payload['cqi_reference_mbps'] != reference(ctx, task)):
            raise ValueError('policy observation/scaler/task mismatch')
    agent = new_agent(ctx, task['policy_seed'])
    agent._ensure_initialized(np.zeros((10, int(payload['input_dim'])), np.float32))
    agent.q_net.load_state_dict(payload['q_state'])
    agent.target_net.load_state_dict(payload['target_state'])
    agent.win = np.asarray(payload['win'], np.float32).copy()
    agent.wres = np.asarray(payload['wres'], np.float32).copy()
    agent.set_eval_mode(True)
    agent.q_net.eval()
    agent.target_net.eval()
    if not original and state_hash(agent) != payload['frozen_parameter_hash']:
        raise ValueError('checkpoint parameter content changed')
    return agent


def evaluate_episode(ctx, task, agent, item, loaded=None, warmup=None, scored=None):
    started = time.perf_counter()
    warmup = ctx['config']['evaluation_warmup_slots'] if warmup is None else warmup
    scored = ctx['config']['evaluation_scored_slots'] if scored is None else scored
    b, tr = loaded if loaded is not None else load_trace(item, task['system'] == 'B00')
    if b.slots != warmup + scored:
        raise ValueError('evaluation must use the full declared episode for terminal packet accounting')
    env = PhysicalAccessEnv(tr, environment_config(ctx['formal']['entry'], task['system'] == 'B00',
                                                  reference(ctx, task)), b, warmup)
    obs, infos = env.reset()
    agent.reset_episode()
    agent.set_eval_mode(True)
    before = state_hash(agent)
    behavior = Behavior()
    carry = 0
    for t in range(warmup + scored):
        if t == warmup:
            carry = sum(sum(pkt[1] < warmup for pkt in q) for q in env.queues)
        backlog = np.array([bool(q) for q in env.queues])
        actions = agent.select_actions(obs, infos)
        nxt, reward, _, record = env.step(actions)
        if t >= warmup:
            behavior.add(env, obs, infos, actions, reward, record, backlog)
        obs, infos = nxt, env.agent_infos()
    result = behavior.metrics()
    carryout = sum(len(q) for q in env.queues)
    if result['generated_packets'] + carry != result['dropped_packets'] + result['completed_packets'] + carryout:
        raise AssertionError('scored packet ledger does not balance')
    if state_hash(agent) != before or agent.env_steps != 0 or len(agent.replay):
        raise AssertionError('evaluation changed parameters or training state')
    return dict(**result, carry_in_packets=carry, carry_out_packets=carryout,
                unfinished_scored_arrivals=result['generated_packets'] - result['dropped_packets']
                                          - result['completed_scored_arrivals'],
                evaluation_parameters_frozen=True, frozen_parameter_hash=before,
                physical_hash=item['physical_hash'], wall_seconds=time.perf_counter() - started)


def check_original(metrics, expected):
    for key, value in expected.items():
        if key == 'episode':
            continue
        if key not in metrics or not np.isclose(metrics[key], value, rtol=1e-8, atol=1e-8):
            raise AssertionError(f'original metric mismatch {key}: {metrics.get(key)} != {value}')


def preflight(ctx):
    verify_dependencies(ctx, True)
    signature = ctx['prepared']['signature']
    cases = ctx['root'] / 'preflight/cases'
    cases.mkdir(parents=True, exist_ok=True)
    done = 0
    for seed in ctx['config']['policy_seeds']:
        for system in ('C00', 'B00'):
            task = next(t for t in ctx['tasks'] if t['task_id'] == f'A_{system}_p{seed}_x{seed}')
            run = ctx['formal_root'] / 'rl_runs' / f'{system}_s{seed}'
            original = read_json(run / 'result.json')
            agent = load_checkpoint(ctx, task, run / 'policy.pt', original['policy_hash'], original=True)
            item = trace_item(ctx, f'E{600000 + seed * 100}')
            loaded = load_trace(item, system == 'B00')
            for owner in ctx['config']['policy_seeds']:
                item = trace_item(ctx, f'E{600000 + owner * 100}')
                case = cases / f'{task["task_id"]}_{item["trace_id"]}.json'
                progress(ctx, 'preflight', 'running', completed=done, total=50,
                         current=f'{task["task_id"]}/{item["trace_id"]}')
                if case.exists():
                    metrics = signed_read(case, signature)
                else:
                    result = evaluate_episode(ctx, task, agent, item,
                                              loaded=loaded if owner == seed else None)
                    metrics = signed_write(case, dict(**result, signature=signature,
                                          task_id=task['task_id'], eval_trace_seed=item['seed']))
                cross_path = (ctx['formal_root'].parent / 'r2_r05c02_dqi_sensitivity_v2_cross_evaluation'
                              / 'cases' / f'{system}_s{seed}_eval{item["seed"]}.json')
                cross = read_json(cross_path)
                # Reproduce all original formal fields against the completed crossed evaluation.
                check_original(metrics, {k: cross[k] for k in original['episodes'][0] if k != 'episode'})
                if owner == seed:
                    check_original(metrics, original['episodes'][0])
                done += 1
                print(f'preflight {done}/50 {task["task_id"]} {item["trace_id"]}', flush=True)
    verify_dependencies(ctx, True)
    gate = signed_write(ctx['root'] / 'preflight.json', dict(signature=signature, passed=True,
                         reproduced_episodes=done, rtol=1e-8, atol=1e-8,
                         case_hashes={str(p): file_hash(p) for p in sorted(cases.glob('*.json'))}))
    progress(ctx, 'preflight', 'completed', completed=50, total=50)
    return gate


def training_task(ctx, task, stage='formal', budget=None):
    started = time.perf_counter()
    c = ctx['config']
    signature = ctx['prepared']['signature']
    out = ctx['root'] / ('training' if stage == 'formal' else 'pilot/training') / task['task_id']
    marker = out / 'result.json'
    if marker.exists():
        result = signed_read(marker, signature)
        if result['task'] != task or result['train_slots'] != (budget or c['train_slots']):
            raise ValueError('completed training task identity differs')
        from .protocol import verify_files
        verify_files(result['artifacts'])
        return result
    out.mkdir(parents=True, exist_ok=True)
    agent = new_agent(ctx, task['policy_seed'], instrument=True)
    agent.set_eval_mode(False)
    total = budget or c['train_slots']
    checkpoints, episodes = [], []
    block = Behavior()
    initial_hash = None
    update_file = out / 'updates.csv'
    behavior_file = out / 'behavior.csv'
    with update_file.open('w', newline='', encoding='utf-8') as uf, behavior_file.open('w', newline='', encoding='utf-8') as bf:
        uw = bw = None
        for episode, item in enumerate(training_items(ctx, task)):
            b, tr = load_trace(item, task['system'] == 'B00')
            env = PhysicalAccessEnv(tr, environment_config(ctx['formal']['entry'], task['system'] == 'B00',
                                                          reference(ctx, task)), b)
            obs, infos = env.reset()
            agent.reset_episode()
            if agent.q_net is not None and np.any(agent.reservoir_states):
                raise AssertionError('ESN state must reset between training episodes')
            agent._ensure_initialized(obs)
            if initial_hash is None:
                initial_hash = state_hash(agent)
            remaining = min(b.slots, total - agent.env_steps)
            episode_start = agent.env_steps
            for local in range(remaining):
                backlog = np.array([bool(q) for q in env.queues])
                actions = agent.select_actions(obs, infos)
                nxt, reward, done, record = env.step(actions)
                ni = env.agent_infos()
                agent.last_update = None
                agent.observe_batch(obs, actions, reward, nxt, done, infos, ni)
                block.add(env, obs, infos, actions, reward, record, backlog)
                obs, infos = nxt, ni
                if agent.last_update is not None:
                    if uw is None:
                        uw = csv.DictWriter(uf, fieldnames=list(agent.last_update))
                        uw.writeheader()
                    uw.writerow(agent.last_update)
                step = agent.env_steps
                if step % c['log_every'] == 0 or step == total:
                    row = dict(learning_step=step, episode_index=episode, local_slot=local + 1,
                               epsilon=float(agent._epsilon()), update_count=agent.update_count,
                               **{k: v for k, v in block.metrics().items() if not isinstance(v, (list, str))})
                    if bw is None:
                        bw = csv.DictWriter(bf, fieldnames=list(row))
                        bw.writeheader()
                    bw.writerow(row)
                    uf.flush()
                    bf.flush()
                    block = Behavior()
                    write_json(out / 'progress.json', dict(signature=signature, status='running',
                               pid=os.getpid(), task=task, learning_step=step, total_slots=total,
                               elapsed_seconds=time.perf_counter() - started))
                    progress(ctx, 'pilot' if stage == 'pilot' else 'train', 'running',
                             current=task['task_id'], learning_step=step, total_slots=total,
                             current_task_seconds=time.perf_counter() - started)
                    print(f'{stage} {task["task_id"]} {step}/{total} slots', flush=True)
                if step % c['checkpoint_every'] == 0:
                    checkpoints.append(save_checkpoint(ctx, task, agent, out / f'checkpoints/step_{step:05}.pt'))
                if step == total:
                    break
            unfinished = sum(len(q) for q in env.queues)
            episodes.append(dict(episode_index=episode, train_trace_seed=item['seed'],
                                 physical_hash=item['physical_hash'], slots=agent.env_steps - episode_start,
                                 terminal_unfinished_packets=unfinished, unfinished_is_drop=False,
                                 global_learning_step=agent.env_steps, replay_size=len(agent.replay)))
            if agent.env_steps == total:
                break
        if agent.env_steps != total:
            raise AssertionError('training budget not fulfilled')
    verify_dependencies(ctx)
    artifacts = {str(p): file_hash(p) for p in [update_file, behavior_file]}
    artifacts.update({x['path']: x['file_sha256'] for x in checkpoints})
    result = dict(signature=signature, task=task, train_slots=total, checkpoints=checkpoints,
                  artifacts=artifacts, episodes=episodes, initial_parameter_hash=initial_hash,
                  final_parameter_hash=state_hash(agent), cqi_reference_mbps=reference(ctx, task),
                  observation_hash=observation_identity(ctx, task), update_count=agent.update_count,
                  training_seconds=time.perf_counter() - started, stage=stage)
    agent.close()
    result = signed_write(marker, result)
    write_json(out / 'progress.json', dict(status='completed', learning_step=total, task=task, signature=signature))
    return result


def pilot(ctx):
    if not signed_read(ctx['root'] / 'preflight.json', ctx['prepared']['signature'])['passed']:
        raise ValueError('behavior preflight first')
    rows = []
    for tid in ctx['config']['pilot_tasks']:
        task = next(t for t in ctx['tasks'] if t['task_id'] == tid)
        run = training_task(ctx, task, stage='pilot', budget=5000)
        agent = load_checkpoint(ctx, task, run['checkpoints'][0]['path'], run['checkpoints'][0]['file_sha256'])
        evaluation = evaluate_episode(ctx, task, agent, trace_item(ctx, 'V820101'))
        rows.append(dict(task_id=tid, training_seconds=run['training_seconds'], train_slots=5000,
                         evaluation_seconds=evaluation['wall_seconds'], goodput_mbps=evaluation['goodput_mbps'],
                         checkpoint_hash=run['checkpoints'][0]['file_sha256'], updates=run['update_count']))
    mean_train = float(np.mean([r['training_seconds'] / 5000 for r in rows]))
    mean_eval = float(np.mean([r['evaluation_seconds'] / 5500 for r in rows]))
    forecast = dict(training_hours=80 * 30000 * mean_train / 3600,
                    evaluation_hours=(80 * 6 * 5 + 80 * 25) * 5500 * mean_eval / 3600,
                    basis='two 5000-slot pilot tasks plus two complete evaluation episodes; estimate, not guarantee')
    forecast['total_hours'] = forecast['training_hours'] + forecast['evaluation_hours']
    result = signed_write(ctx['root'] / 'pilot.json', dict(signature=ctx['prepared']['signature'], passed=True,
                          tasks=rows, forecast=forecast, formally_completed_tasks=0,
                          pilot_selection='fixed IDs, no performance screening'))
    progress(ctx, 'pilot', 'completed', completed=2, total=2)
    return result


def freeze(ctx):
    from .protocol import verify_files
    signature = ctx['prepared']['signature']
    pre = signed_read(ctx['root'] / 'preflight.json', signature)
    pil = signed_read(ctx['root'] / 'pilot.json', signature)
    tests = read_json(ctx['root'] / 'validation.json')
    if not pre['passed'] or not pil['passed'] or not tests['passed'] or tests['source_hashes'] != ctx['sources']:
        raise ValueError('preflight, pilot and matching behavior tests must pass before freeze')
    verify_dependencies(ctx, True)
    verify_files(pre['case_hashes'])
    marker = ctx['root'] / 'diagnostic_frozen.json'
    gate_files = {str(ctx['root'] / name): file_hash(ctx['root'] / name)
                  for name in ('prepared.json', 'preflight.json', 'pilot.json', 'validation.json')}
    if marker.exists():
        old = read_json(marker)
        if old['signature'] != signature or old['gate_files'] != gate_files:
            raise ValueError('existing freeze differs; never overwrite a frozen protocol')
        return old
    frozen = dict(signature=signature, gate_files=gate_files, tasks=ctx['tasks'], expected_training_tasks=80,
                  validation_episodes=2400, test_episodes=2000, forecast=pil['forecast'],
                  final_checkpoint_selection='fixed 30000 slots; no best checkpoint selection',
                  evaluation_use='diagnosis on seen tests; future adoption requires independent confirmation')
    write_json(marker, frozen)
    progress(ctx, 'freeze', 'completed', formal_training_started=False, training_tasks=80)
    return frozen


def train(ctx, task_ids=None):
    verify_dependencies(ctx, True)
    selected = [t for t in ctx['tasks'] if task_ids is None or t['task_id'] in task_ids]
    if task_ids is not None and set(task_ids) != {t['task_id'] for t in selected}:
        raise ValueError('unknown task ID')
    completed = 0
    start = time.perf_counter()
    for task in selected:
        training_task(ctx, task)
        completed += 1
        print(f'train completed {completed}/{len(selected)}: {task["task_id"]}', flush=True)
    progress(ctx, 'train', 'completed', selected_completed=completed, selected_total=len(selected),
             wall_seconds=time.perf_counter() - start)
    return dict(completed=completed, selected=len(selected))


def evaluate(ctx, task_ids=None):
    verify_dependencies(ctx, True)
    selected = [t for t in ctx['tasks'] if task_ids is None or t['task_id'] in task_ids]
    if task_ids is not None and set(task_ids) != {t['task_id'] for t in selected}:
        raise ValueError('unknown task ID')
    done = 0
    signature = ctx['prepared']['signature']
    started = time.perf_counter()
    for task in selected:
        out = ctx['root'] / 'evaluation' / task['task_id']
        out.mkdir(parents=True, exist_ok=True)
        run = signed_read(ctx['root'] / 'training' / task['task_id'] / 'result.json', signature)
        if run['task'] != task or len(run['checkpoints']) != 6 or run['train_slots'] != 30000:
            raise ValueError('complete matching training required before evaluation')
        from .protocol import verify_files
        verify_files(run['artifacts'])
        agents = {cp['learning_step']: load_checkpoint(ctx, task, cp['path'], cp['file_sha256'])
                  for cp in run['checkpoints']}
        files = []
        for item in [x for x in ctx['prepared']['traces'] if x['kind'] in ('validation', 'test_seen')]:
            steps = sorted(agents) if item['kind'] == 'validation' else [30000]
            loaded = None
            for step in steps:
                case = out / f'{item["kind"]}_step{step:05}_{item["trace_id"]}.json'
                progress(ctx, 'evaluate', 'running', current=f'{task["task_id"]}/{step}/{item["trace_id"]}',
                         selected_episodes_completed=done, selected_episodes_total=len(selected) * 55)
                if case.exists():
                    row = signed_read(case, signature)
                    if row['task'] != task or row['learning_step'] != step or row['eval_trace_seed'] != item['seed']:
                        raise ValueError('evaluation case identity mismatch')
                else:
                    if loaded is None:
                        loaded = load_trace(item, task['system'] == 'B00')
                    metrics = evaluate_episode(ctx, task, agents[step], item, loaded)
                    row = signed_write(case, dict(**metrics, signature=signature, task=task, learning_step=step,
                                                eval_trace_seed=item['seed'], pool=item['kind'],
                                                observation_hash=observation_identity(ctx, task)))
                if (task['arm'] == 'A' and task['policy_seed'] == task['train_trace_seed']
                        and item['kind'] == 'test_seen' and item['owner_seed'] == task['policy_seed']):
                    original = read_json(ctx['formal_root'] / 'rl_runs'
                                         / f'{task["system"]}_s{task["policy_seed"]}' / 'result.json')
                    check_original(row, original['episodes'][item['original_episode']])
                files.append(str(case))
                done += 1
        verify_dependencies(ctx)
        signed_write(out / 'result.json', dict(signature=signature, task=task, episodes=len(files),
                     artifacts={path: file_hash(path) for path in files}, research_confirmation=False))
        print(f'evaluation completed {task["task_id"]}: {done}/{len(selected) * 55}', flush=True)
    progress(ctx, 'evaluate', 'completed', selected_episodes_completed=done,
             selected_episodes_total=len(selected) * 55, wall_seconds=time.perf_counter() - started)
    return dict(episodes=done)


