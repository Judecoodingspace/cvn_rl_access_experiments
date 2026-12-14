"""Legacy per-episode identity and paired costs on a policy-independent state pool."""
from __future__ import annotations

import copy
from contextlib import ExitStack
import time

import numpy as np

from cvn_rl.experiments.dyna_esn_v1 import engine as base
from cvn_rl.experiments.dyna_esn_v4.agents import Controller, value_hash
from cvn_rl.experiments.dyna_esn_v4.evaluation import frozen, summary_ms
from cvn_rl.simulation.multi_env import MultiVehicleAccessEnv


def final_specs(config, training_seed):
    f = config['final_evaluation']
    return [dict(seed=base.final_seed(training_seed, i), episode_index=i,
                 split=f['split_template'].format(episode=i), warmup=f['warmup_slots'],
                 scored=f['scored_slots']) for i in f['episode_indices']]


def validation_specs(config):
    return [dict(seed=s, episode_index=i, split='v5_validation_independent',
                 warmup=config['validation_warmup'], scored=config['validation_scored'])
            for i, s in enumerate(config['validation_seeds'])]


def score(agent, case, specs, record_sink=None):
    """Merge numerators/denominators within a policy, preserving actual inventory."""
    pooled, rows = base.Counts(), []
    with frozen(agent):
        for spec in specs:
            warmup, scored = spec['warmup'], spec['scored']
            trace = base.trace(case, spec['seed'], warmup + scored, spec['split'])
            env = MultiVehicleAccessEnv(trace, case)
            obs, infos = env.reset()
            agent.reset_episode()
            counts, requests = base.Counts(), np.zeros(agent.m, dtype=int)
            initial = None
            for slot in range(trace.slots):
                if slot == warmup:
                    initial = sum(map(len, env.queues)) - int(env._arrivals_this_slot.sum()) + int(env._drops_this_slot.sum())
                actions = agent.select_actions(obs, infos)
                if any(not i['action_mask'][a] for i, a in zip(infos, actions)):
                    raise AssertionError('invalid greedy action')
                obs, _, _, record = env.step(actions)
                infos = env.agent_infos()
                if slot >= warmup:
                    counts.add(record)
                    pooled.add(record)
                    active = np.asarray(record['attempted'], dtype=bool)
                    np.add.at(requests, np.asarray(record['channels'])[active], 1)
                    if record_sink is not None:  # Only short preflight/tests retain records.
                        record_sink.append(record)
            final = sum(map(len, env.queues))
            row = counts.result(agent.n)
            if initial + row['generated_packets'] - row['dropped_packets'] - row['completed_packets'] != final:
                raise AssertionError('packet inventory imbalance')
            if row['attempted'] != row['transmitted'] + row['contention_lost']:
                raise AssertionError('MAC accounting imbalance')
            row.update(initial_inventory=initial, final_inventory=final, unfinished_packets=final,
                seed=int(spec['seed']), episode_index=spec['episode_index'], split=spec['split'],
                warmup_slots=warmup, scored_slots=scored, trace_hash=trace.trace_hash(),
                physical_trace_hash=trace.physical_trace_hash(),
                request_channel_top1_fraction=float(requests.max() / max(requests.sum(), 1)))
            rows.append(row)
    metrics = pooled.result(agent.n)
    metrics.update(initial_inventory=sum(r['initial_inventory'] for r in rows),
        final_inventory=sum(r['final_inventory'] for r in rows), episode_count=len(rows),
        request_channel_top1_fraction=float(np.mean([r['request_channel_top1_fraction'] for r in rows])),
        evaluation_parameters_frozen=True, evaluation_runtime_restored=True)
    metrics['unfinished_packets'] = metrics['final_inventory']
    return dict(metrics=metrics, episodes=rows, parameter_hash=agent.parameter_hash())


class ArchitectureProxy(Controller):
    """Original ESN structure with explicit prohibition on all training entry points."""
    def __init__(self, env, seed):
        super().__init__('proposed_esn_ddqn', env, seed, {})
        self.eval_mode = True

    def observe(self, *args, **kwargs):
        raise AssertionError('ESN architecture proxy must never receive training feedback')

    def train_block(self):
        raise AssertionError('ESN architecture proxy must never train')

    def assert_untrained(self):
        if self.env_steps != 0 or len(self.policy.replay) or self.policy.optimizer.state or self.last is not None:
            raise AssertionError('ESN architecture proxy training state is not empty')


def architecture(agent, observation_dim):
    p, desc = agent.policy, agent.description()
    if agent.is_dyna:
        h, a = p.win.shape[0], p.wq.shape[0]
        readout_macs = h * a
    else:
        h, a = p.win.shape[0], 1 + 2 * agent.m
        readout_macs = (observation_dim + h) * a
    macs = observation_dim * h + h * h + readout_macs
    return dict(**desc, observation_dim=observation_dim, actions=a, hidden_size=h,
        inference_weights=desc['q_trainable'] + desc['q_fixed'],
        dense_macs_per_vt=macs, dense_macs_n10=macs * agent.n,
        operation_unit='dense multiply-accumulates, not full FLOPs',
        excluded_operations='tanh, normalization, biases, state/mask construction and comparisons',
        model_used_for_inference=False)


def assert_architecture(proxy, expected, observation_dim):
    proxy.assert_untrained()
    actual = architecture(proxy, observation_dim)
    for key, field in [('observation_dim', 'observation_dim'), ('trainable', 'q_trainable'),
                       ('fixed_reservoir', 'q_fixed'), ('inference_weights', 'inference_weights')]:
        if actual[field] != expected[key]:
            raise AssertionError('historical ESN architecture differs: ' + key)
    return actual


def state_pool(case, config):
    trace = base.trace(case, config['state_pool_seed'], config['state_pool_slots'], 'v5_efficiency_reference')
    env = MultiVehicleAccessEnv(trace, case)
    obs, infos = env.reset()
    rng, frames = np.random.default_rng(config['state_pool_seed']), []
    for _ in range(trace.slots):
        dynamic = copy.deepcopy({k: v for k, v in vars(env).items() if k not in ('trace', 'config')})
        frames.append(dict(environment=dynamic, input_hash=value_hash((obs, infos))))
        actions = []
        for info in infos:
            legal = np.flatnonzero(info['action_mask'])
            nonzero = legal[legal != 0]
            actions.append(int(rng.choice(nonzero)) if len(nonzero) else 0)
        obs, _, _, _ = env.step(actions)
        infos = env.agent_infos()
    identity = value_hash([f['input_hash'] for f in frames])
    return env, frames, dict(pool_hash=identity, trace_hash=trace.trace_hash(),
        pool_seed=config['state_pool_seed'], pool_slots=len(frames),
        collector=config['state_pool_collector'], input_hashes=[f['input_hash'] for f in frames])


def paired_cost(dyna, proxy, pool, config, dyna_weight_source='formal_final_training_checkpoint'):
    env, frames, identity = pool
    warm, reps = config['warmup_repetitions'], config['measured_repetitions']
    if warm + reps > len(frames) or reps < 1:
        raise ValueError('insufficient shared input frames')
    agents = {'dyna_esn_B': dyna, 'esn_ddqn_architecture_proxy': proxy}
    values = {key: dict(package=[], policy=[]) for key in agents}
    observed = {key: [] for key in agents}
    orders = []
    with ExitStack() as stack:
        for agent in agents.values():
            stack.enter_context(frozen(agent))
            agent.reset_episode()
        for index, frame in enumerate(frames[:warm + reps]):
            order = list(agents) if index % 2 == 0 else list(reversed(agents))
            orders.append(order)
            for method in order:
                agent = agents[method]
                env.__dict__.update(frame['environment'])  # Snapshot restore is outside timed scope.
                start = time.perf_counter_ns()
                obs, infos = env._observations(), env.agent_infos()
                ready = time.perf_counter_ns()
                actions = agent.select_actions(obs, infos)
                stop = time.perf_counter_ns()
                digest = value_hash((obs, infos))
                if digest != frame['input_hash']:
                    raise AssertionError('paired methods did not receive identical inputs')
                observed[method].append(digest)
                if any(not i['action_mask'][a] for i, a in zip(infos, actions)):
                    raise AssertionError('invalid efficiency action')
                if index >= warm:
                    values[method]['package'].append((stop - start) / 1e6)
                    values[method]['policy'].append((stop - ready) / 1e6)
    proxy.assert_untrained()
    rows = []
    for method, agent in agents.items():
        desc = {**architecture(agent, env._observations().shape[1]), 'method': method}
        rows.append(dict(**desc, batch_size=agent.n,
            local_decision=summary_ms(values[method]['package']), policy_only=summary_ms(values[method]['policy']),
            weight_source=dyna_weight_source if agent.is_dyna else config['esn_weight_source'],
            parameter_hash=agent.parameter_hash(), observe_calls=0, gradient_updates_during_measurement=0,
            input_sequence_hash=value_hash(observed[method]), runtime_restored=True,
            scope='N10 state+mask construction and policy; excludes snapshot restore, env.step, BS prediction and links'))
    if rows[0]['input_sequence_hash'] != rows[1]['input_sequence_hash']:
        raise AssertionError('input sequence mismatch')
    return dict(rows=rows, **identity, measurement_order='alternating paired',
        measured_frames=reps, warmup_frames=warm, order_hash=value_hash(orders),
        first_two_orders=orders[:2], esn_training_joint_slots=0, esn_gradient_updates=0,
        model_training_excluded=True, backend_difference_disclosed=True)
