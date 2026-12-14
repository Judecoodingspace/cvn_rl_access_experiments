from __future__ import annotations
from dataclasses import asdict
import copy
from pathlib import Path
import time
import numpy as np
import torch

from cvn_rl.agents.shared_multi import SharedDQNAgent, SharedLSTMDDQNAgent, RuntimeSnapshot
from cvn_rl.experiments.r5c2_controlled.rl.engine import tree_hash, capture_rng, restore_rng, assert_finite
from cvn_rl.experiments.r5c2_v2.environment import STATE
from .protocol import file_hash, read_json, signed_write, signed_read, runtime
from .inputs import load_case, make_env, reference


class TrackedDDQN(SharedDQNAgent):
    def _update_network(self):
        super()._update_network()
        self.gradient_updates += 1


def new_agent(ctx, task, obs, device='cuda'):
    torch.set_num_threads(ctx['config']['torch_threads'])
    b = task['backbone']; settings = ctx['config']['agent_settings'][b]
    if b == 'ddqn_no_esn':
        agent = TrackedDDQN(b, 10, 10, task['seed'], esn=False, double_q=True, **settings)
        agent.gradient_updates = 0
    elif b == 'lstm_ddqn':
        agent = SharedLSTMDDQNAgent(b, 10, 10, task['seed'], **settings)
    else:
        raise ValueError('unknown extension backbone')
    agent.device = torch.device(device); agent._ensure_initialized(obs); agent.reset_episode()
    if agent.input_dim != 77:
        raise ValueError('first-round observation must have 77 columns')
    return agent


def network_hash(agent):
    return tree_hash({'online': agent.q_net.state_dict(), 'target': agent.target_net.state_dict()})


def replay_hash(agent):
    if hasattr(agent.replay, 'streams'):
        return tree_hash({k: [asdict(x) for x in v] for k, v in agent.replay.streams.items()})
    return tree_hash([asdict(x) for x in agent.replay.data])


def seal(agent):
    replay = {'size': len(agent.replay)}
    if hasattr(agent.replay, 'num_windows'):
        replay['windows'] = agent.replay.num_windows
    return tree_hash({'network': network_hash(agent), 'optimizer': agent.optimizer.state_dict(), 'replay': replay,
                      'env_steps': agent.env_steps, 'updates': agent.gradient_updates})


def checkpoint_spec(ctx, task, steps):
    return {'signature': ctx['signature'], 'task': task, 'steps': steps, 'schema': STATE, 'input_dimension': 77,
            'settings': ctx['config']['agent_settings'][task['backbone']], 'input_signature': ctx['input_signature'],
            'DQI_model': ctx['models'][task['target_id']], 'CQI_reference_mbps': reference(ctx),
            'first_protocol_hash': ctx['first']['protocol_hash']}


def save_checkpoint(ctx, task, agent, folder):
    folder.mkdir(parents=True, exist_ok=True); target = folder / 'policy.pt'; tmp = folder / 'policy.partial.pt'
    payload = {'spec': checkpoint_spec(ctx, task, agent.env_steps), 'q': agent.q_net.state_dict(),
               'target': agent.target_net.state_dict(), 'runtime': asdict(agent.snapshot_runtime_state()),
               'gradient_updates': agent.gradient_updates, 'network_hash': network_hash(agent)}
    torch.save(payload, tmp); tmp.replace(target)
    return signed_write(folder / 'checkpoint.json', {'signature': ctx['signature'], 'spec': payload['spec'],
                         'file_sha256': file_hash(target), 'network_hash': payload['network_hash']})


def load_checkpoint(ctx, task, folder, device='cuda', expected_steps=30000):
    meta = signed_read(folder / 'checkpoint.json', ctx['signature'])
    expected = checkpoint_spec(ctx, task, expected_steps)
    if meta['spec'] != expected or file_hash(folder / 'policy.pt') != meta['file_sha256']:
        raise ValueError('checkpoint task/type/source/steps/hash mismatch')
    payload = torch.load(folder / 'policy.pt', map_location=device, weights_only=False)
    if payload['spec'] != expected:
        raise ValueError('checkpoint payload differs')
    agent = new_agent(ctx, task, np.zeros((10, 77)), device)
    agent.q_net.load_state_dict(payload['q']); agent.target_net.load_state_dict(payload['target'])
    agent.env_steps = expected_steps; agent.gradient_updates = payload['gradient_updates']
    agent.restore_runtime_state(RuntimeSnapshot(**payload['runtime']))
    if network_hash(agent) != meta['network_hash'] or payload['network_hash'] != meta['network_hash']:
        raise ValueError('loaded networks differ')
    assert_finite(agent)
    return agent


def evaluate_episode(ctx, agent, task, bundle, trace, warmup=500, scored=5000, episode=0, progress=None):
    env = make_env(ctx, task['condition_id'], trace, bundle, warmup)
    before = seal(agent); memory = agent.snapshot_runtime_state(); rng = capture_rng()
    modes = (agent.q_net.training, agent.target_net.training); rows = []; carry = 0; carry_bits = 0.
    score = {'served_bits': 0., 'generated_packets': 0, 'dropped_packets': 0, 'completed_packets': 0,
             'completed_scored_arrivals': 0, 'pu_access_count': 0, 'transmission_count': 0,
             'pu_interference_count': 0, 'busy_channel_slots': 0, 'attempted_count': 0,
             'contention_lost_count': 0, 'overlay_bits': 0., 'underlay_bits': 0.}
    try:
        agent.set_eval_mode(True); agent.q_net.eval(); agent.target_net.eval()
        obs, infos = env.reset(); agent.reset_episode()
        for t in range(warmup + scored):
            if t == warmup:
                # env.step has already applied score-boundary arrivals before this slot.
                carry = sum(sum(pkt[1] < warmup for pkt in q) for q in env.queues)
                carry_bits = sum(sum(pkt[0] for pkt in q if pkt[1] < warmup) for q in env.queues)
            actions = agent.select_actions(obs, infos)
            obs, _, _, record = env.step(actions); infos = env.agent_infos()
            if t >= warmup:
                for key, field in [('generated_packets', 'packet_generated'), ('dropped_packets', 'packet_dropped'),
                                   ('completed_packets', 'packet_completed'), ('completed_scored_arrivals', 'window_arrival_completed'),
                                   ('pu_access_count', 'pu_access_violation'), ('transmission_count', 'transmitted'),
                                   ('pu_interference_count', 'pu_violation_per_channel'), ('busy_channel_slots', 'pu_busy_channels'),
                                   ('attempted_count', 'attempted'), ('contention_lost_count', 'contention_lost')]:
                    score[key] += int(np.sum(record[field]))
                score['served_bits'] += float(record['served_bits'].sum())
                score['overlay_bits'] += float(record['served_bits'][record['overlay_transmitted']].sum())
                score['underlay_bits'] += float(record['served_bits'][record['underlay_transmitted']].sum())
                rows.append({'action_indices': np.asarray(actions, np.int16), **{k: np.asarray(record[k]).copy() for k in [
                    'served_bits', 'packet_generated', 'packet_dropped', 'packet_completed', 'transmitted',
                    'pu_access_violation', 'pu_violation_per_channel', 'queue_lengths', 'contention_lost',
                    'overlay_transmitted', 'underlay_transmitted']}})
            if progress and (t+1) % 200 == 0:
                progress.update(phase='evaluation warmup' if t < warmup else 'evaluation scored',
                                evaluation_episode=episode+1, evaluation_slot=t+1, evaluation_total_slots=warmup+scored)
        carryout = sum(len(q) for q in env.queues)
        if score['generated_packets'] + carry != score['dropped_packets'] + score['completed_packets'] + carryout:
            raise AssertionError('score-boundary packet book does not balance')
        total_residual = sum(sum(pkt[0] for pkt in q) for q in env.queues)
        np.testing.assert_allclose(carry_bits + score['generated_packets']*32000,
            score['dropped_packets']*32000 + score['served_bits'] + total_residual, rtol=0, atol=1e-4)
        score.update(episode=episode, scored_slots=scored, warmup_slots=warmup, carry_in_packets=carry,
                     carry_out_packets=carryout, unfinished_scored_arrivals=score['generated_packets']-score['dropped_packets']-score['completed_scored_arrivals'],
                     goodput_mbps=score['served_bits']/(scored*.001)/1e6,
                     per_vt_goodput_mbps=score['served_bits']/(scored*.001)/1e7,
                     plr=score['dropped_packets']/max(score['generated_packets'], 1),
                     pu_access_rate=score['pu_access_count']/max(score['transmission_count'], 1),
                     pu_interference_rate=score['pu_interference_count']/(scored*10), channel_slots=scored*10,
                     pu_active_interference_rate=score['pu_interference_count']/max(score['busy_channel_slots'], 1),
                     packet_count_conserved=True, packet_bits_conserved=True)
        if score['unfinished_scored_arrivals'] < 0:
            raise AssertionError('negative unfinished arrivals')
        return score, {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    finally:
        agent.restore_runtime_state(memory); agent.q_net.train(modes[0]); agent.target_net.train(modes[1]); restore_rng(rng)
        if before != seal(agent) or tree_hash(asdict(memory)) != tree_hash(asdict(agent.snapshot_runtime_state())) or tree_hash(rng) != tree_hash(capture_rng()):
            raise AssertionError('evaluation changed policy/learner/memory/RNG')


def train_agent(ctx, task, bundle, trace, slots, device='cuda', progress=None):
    env = make_env(ctx, task['condition_id'], trace, bundle)
    obs, infos = env.reset(); agent = new_agent(ctx, task, obs, device)
    initial = network_hash(agent); started = time.perf_counter(); blocks = []; last = started
    for step in range(1, slots+1):
        actions = agent.select_actions(obs, infos); nxt, reward, done, _ = env.step(actions); ni = env.agent_infos()
        agent.observe_batch(obs, actions, reward, nxt, done, infos, ni); obs, infos = nxt, ni
        if progress and step % 100 == 0:
            progress.update(phase='learning', learning_step=step, train_slots=slots)
        if step % 1000 == 0:
            if agent.device.type == 'cuda':
                torch.cuda.synchronize(agent.device)
            now = time.perf_counter(); blocks.append({'end_step': step, 'seconds': now-last}); last=now
            print(f"{task['id']} learning={step}/{slots} updates={agent.gradient_updates}", flush=True)
    assert_finite(agent)
    if agent.env_steps != slots or not agent.gradient_updates or initial == network_hash(agent):
        raise AssertionError('actual learning not completed')
    if slots == 30000 and not done:
        raise AssertionError('continuous original train core must end at 30000')
    return agent, {'train_slots': slots, 'gradient_updates': agent.gradient_updates, 'network_changed': True,
                   'training_seconds': time.perf_counter()-started, 'timing_blocks': blocks,
                   'replay_size': len(agent.replay), 'sequence_windows': getattr(agent.replay, 'num_windows', None)}


def require_freeze(ctx, device):
    frozen = signed_read(ctx['root'] / 'science_frozen.json', ctx['signature'])
    if not frozen.get('passed') or set(frozen['gates']) != {'prepared.json','task_manifest.json','validation.json','pilot.json'}:
        raise ValueError('all four independent scientific gates are required')
    if frozen['runtime'] != runtime(device, ctx['config']['torch_threads']):
        raise ValueError('runtime differs from prepared CUDA pilot')
    for name, h in frozen['gates'].items():
        if file_hash(ctx['root'] / name) != h:
            raise ValueError('scientific gate changed')
    for name in ['validation.json','pilot.json']:
        gate=signed_read(ctx['root']/name,ctx['signature'])
        if not gate.get('passed'): raise ValueError('scientific gate failed')
    pilot=signed_read(ctx['root']/'pilot.json',ctx['signature'])
    for rel,h in pilot['files'].items():
        if file_hash(ctx['root']/rel)!=h: raise ValueError('pilot artifact changed')
    if frozen['tasks'] != ctx['tasks']:
        raise ValueError('task matrix changed')
    return frozen


def validate_completed(ctx, task, folder):
    result = signed_read(folder / 'completed.json', ctx['signature'])
    if result['task'] != task or result['train_slots'] != 30000 or len(result['episodes']) != 5:
        raise ValueError('completed task identity differs')
    for rel, h in result['files'].items():
        if file_hash(folder / rel) != h:
            raise ValueError('completed artifact changed')
    return result


def run_task(ctx, task, device='cuda', resume=False, progress=None):
    folder = ctx['root'] / 'runs' / task['id']; folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'completed.json').exists():
        if not resume:
            raise FileExistsError('completed policy exists; use Resume')
        return validate_completed(ctx, task, folder)
    marker = folder / 'trained.json'
    if marker.exists():
        if not resume:
            raise FileExistsError('trained checkpoint exists; use Resume')
        trained = signed_read(marker, ctx['signature'])
        if trained['task'] != task:
            raise ValueError('trained task differs')
        agent = load_checkpoint(ctx, task, folder, device)
    else:
        if any(folder.iterdir()) and not resume:
            raise FileExistsError('incomplete training exists; Resume restarts from step0')
        core = next(r for r in ctx['cores'] if r['id'] == f"train_s{task['seed']}")
        b, trace, meta = load_case(ctx, task['condition_id'], core)
        agent, timing = train_agent(ctx, task, b, trace, 30000, device, progress)
        checkpoint = save_checkpoint(ctx, task, agent, folder)
        trained = signed_write(marker, {'signature': ctx['signature'], 'task': task, **timing,
                               'checkpoint_metadata_sha256': file_hash(folder/'checkpoint.json'),
                               'train_physical_hash': meta['physical_hash'], 'train_theta_hash': meta['theta_hash'],
                               'research_evidence': True})
        del agent, b, trace
        agent = load_checkpoint(ctx, task, folder, device)
    if file_hash(folder/'checkpoint.json') != trained['checkpoint_metadata_sha256']:
        raise ValueError('checkpoint training record differs')
    episodes = []
    for e in range(5):
        record_path = folder / f'episode_{e:02}.json'
        core = next(r for r in ctx['cores'] if r['id'] == f"eval_s{task['seed']}_e{e}")
        if record_path.exists():
            if not resume:
                raise FileExistsError('evaluation exists; use Resume')
            record = signed_read(record_path, ctx['signature'])
            if record['task'] != task or record['core'] != core or file_hash(record_path.with_suffix('.npz')) != record['slots_sha256'] or record['checkpoint_metadata_sha256'] != trained['checkpoint_metadata_sha256']:
                raise ValueError('completed evaluation identity/hash differs')
        else:
            b, trace, meta = load_case(ctx, task['condition_id'], core)
            score, arrays = evaluate_episode(ctx, agent, task, b, trace, 500, 5000, e, progress)
            temp = record_path.with_suffix('.partial.npz'); np.savez_compressed(temp, **arrays); temp.replace(record_path.with_suffix('.npz'))
            record = signed_write(record_path, {'signature': ctx['signature'], 'task': task, 'core': core,
                                  'metrics': score, 'slots_sha256': file_hash(record_path.with_suffix('.npz')),
                                  'physical_hash': meta['physical_hash'], 'theta_hash': meta['theta_hash'],
                                  'checkpoint_metadata_sha256': trained['checkpoint_metadata_sha256'],
                                  'evaluation_parameters_frozen': True, 'runtime_and_rng_restored': True,
                                  'research_evidence': True})
            del b, trace, arrays
        episodes.append(record)
        if progress:
            progress.update(completed_episodes=len(list((ctx['root']/'runs').glob('*/episode_*.json'))))
    files = {p.name: file_hash(p) for p in folder.iterdir() if p.is_file() and p.name != 'completed.json' and '.partial.' not in p.name}
    result = signed_write(folder/'completed.json', {'signature': ctx['signature'], 'task': task, 'train_slots': 30000,
                          'episodes': episodes, 'files': files, 'research_evidence': True})
    print(f"completed {task['id']}: 30000 training slots + 5 final episodes", flush=True)
    return result
