"""Paired traces, scored-window accounting and frozen local decision costs."""
from __future__ import annotations

from contextlib import contextmanager
import time

import numpy as np

from cvn_rl.experiments.dyna_esn_v1 import engine as base
from cvn_rl.simulation.multi_env import MultiVehicleAccessEnv


@contextmanager
def frozen(agent):
    before, snapshot = agent.runtime_hash(), agent.snapshot_runtime()
    try:
        agent.eval_mode = True
        yield
    finally:
        agent.restore_runtime(snapshot)
        if agent.runtime_hash() != before:
            raise AssertionError('evaluation changed training parameters/optimizer/replay/RNG/hidden')


def score(agent, case, seeds, warmup, scored, split):
    pooled, rows = base.Counts(), []
    with frozen(agent):
        for seed in seeds:
            trace = base.trace(case, seed, warmup + scored, split)
            env = MultiVehicleAccessEnv(trace, case)
            obs, infos = env.reset()
            agent.reset_episode()
            counts, requests = base.Counts(), np.zeros(agent.m, dtype=int)
            initial = None
            for slot in range(trace.slots):
                if slot == warmup:
                    initial = sum(len(q) for q in env.queues) - int(env._arrivals_this_slot.sum()) + int(env._drops_this_slot.sum())
                actions = agent.select_actions(obs, infos)
                if any(not info['action_mask'][a] for info,a in zip(infos, actions)):
                    raise AssertionError('invalid greedy action')
                obs, _reward, _done, record = env.step(actions)
                infos = env.agent_infos()
                if slot >= warmup:
                    counts.add(record)
                    pooled.add(record)
                    active = np.asarray(record['attempted'], dtype=bool)
                    np.add.at(requests, np.asarray(record['channels'])[active], 1)
            final = sum(len(q) for q in env.queues)
            result = counts.result(agent.n)
            if initial + result['generated_packets'] - result['dropped_packets'] - result['completed_packets'] != final:
                raise AssertionError('scored-window packet imbalance')
            if result['attempted'] != result['transmitted'] + result['contention_lost']:
                raise AssertionError('request accounting mismatch')
            result.update(initial_inventory=initial, final_inventory=final, unfinished_packets=final,
                seed=int(seed), warmup_slots=warmup, trace_hash=trace.trace_hash(), physical_trace_hash=trace.physical_trace_hash(),
                request_channel_top1_fraction=float(requests.max() / max(requests.sum(), 1)))
            rows.append(result)
    metrics = pooled.result(agent.n)
    metrics.update(initial_inventory=sum(r['initial_inventory'] for r in rows),
        final_inventory=sum(r['final_inventory'] for r in rows), episode_count=len(rows),
        request_channel_top1_fraction=float(np.mean([r['request_channel_top1_fraction'] for r in rows])),
        evaluation_parameters_frozen=True, evaluation_runtime_restored=True)
    metrics['unfinished_packets'] = metrics['final_inventory']
    return dict(metrics=metrics, episodes=rows, parameter_hash=agent.parameter_hash())


def summary_ms(values):
    return dict(mean_ms=float(np.mean(values)), p50_ms=float(np.quantile(values, .5)),
                p95_ms=float(np.quantile(values, .95)), repetitions=len(values))


def inference_cost(agent, env, repetitions):
    package, policy = [], []
    with frozen(agent):
        agent.reset_episode()
        for index in range(repetitions + 20):
            start = time.perf_counter_ns()
            obs, infos = env._observations(), env.agent_infos()
            ready = time.perf_counter_ns()
            agent.select_actions(obs, infos)
            stop = time.perf_counter_ns()
            if index >= 20:
                package.append((stop - start) / 1e6)
                policy.append((stop - ready) / 1e6)
    return dict(batch_size=agent.n, local_decision=summary_ms(package), policy_only=summary_ms(policy),
        scope='all-VT state+mask construction and policy decision; excludes env.step, BS prediction and links',
        policy_scope='all-VT codec/encoder/network and masked selection', **agent.description())


def stability(rows, definition):
    lookup = {int(r['joint_slots']):r for r in rows}
    if not all(point in lookup for point in definition['points']):
        return dict(checked=False, stable=None, status='missing_validation_points')
    group = [lookup[p]['metrics'] for p in definition['points']]
    gp = [r['per_vt_goodput_mbps'] for r in group]
    plr = [r['plr'] for r in group]
    g_range = (max(gp) - min(gp)) / max(float(np.mean(gp)), 1e-12)
    p_range = max(plr) - min(plr)
    stable = g_range <= definition['goodput_relative_range_max'] and p_range <= definition['plr_absolute_range_max']
    return dict(checked=True, stable=bool(stable), status='late_window_stable' if stable else 'budget_limited_unstable',
                goodput_relative_range=g_range, plr_absolute_range=p_range, mathematical_convergence_certified=False)
