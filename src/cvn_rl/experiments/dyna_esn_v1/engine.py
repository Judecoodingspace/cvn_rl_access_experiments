from __future__ import annotations

import copy
import csv
import gc
import hashlib
import json
import os
import pickle
import platform
import shutil
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import psutil

from cvn_rl.simulation.multi_env import MultiVehicleAccessEnv
from cvn_rl.simulation.multi_traces import generate_multi_vehicle_trace
from .agent import DynaESN

ROOT = Path(__file__).resolve().parents[4]
CONFIG = ROOT / 'configs/r2c3_dyna_esn_table_v_vi_v1.json'
DESIGN = ROOT / 'revision_round2/review_comments/action_plans/r2c3_dyna_esn/design'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def context():
    config = read_json(CONFIG)
    legacy = ROOT / config['historical_run']
    if sha(legacy / 'config.frozen.json') != config['historical_config_sha256']:
        raise ValueError('historical config changed')
    if sha(legacy / 'tables/final_checkpoint_results.csv') != config['historical_results_sha256']:
        raise ValueError('historical results changed')
    frozen = read_json(legacy / 'config.frozen.json')
    if (config['training_slots'] != 30000 or config['seeds'] != [1, 2, 3, 4, 5]
            or config['evaluation_episodes'] != 5 or config['evaluation_slots'] != 5000):
        raise ValueError('unregistered formal matrix')
    if frozen['descriptors']['source'] != 'generated' or frozen['descriptors']['require_frozen_models']:
        raise ValueError('historical guidance source differs')
    cases = []
    for scenario in frozen['scenarios']:
        case = {**copy.deepcopy(frozen), **copy.deepcopy({k: v for k, v in scenario.items() if k != 'name'})}
        if case['num_vehicles'] != 10 or case['num_channels'] not in [10, 15]:
            raise ValueError('invalid case')
        cases.append((scenario['name'], case))
    paths = [CONFIG, DESIGN / 'experiment_contract_v0_1_20261017.md', DESIGN / 'implementation_plan_20261017.md',
             ROOT / 'scripts/dyna_esn_table_v_vi.py', ROOT / 'tests/test_dyna_esn_v1.py',
             legacy / 'config.frozen.json', legacy / 'tables/final_checkpoint_results.csv',
             ROOT / 'src/cvn_rl/multi_metrics.py', ROOT / 'src/cvn_rl/metrics.py',
             ROOT / 'src/cvn_rl/experiments/multi_vehicle_runner.py']
    paths += sorted(Path(__file__).parent.glob('*.py'))
    paths += sorted((ROOT / 'src/cvn_rl/simulation').glob('*.py'))
    sources = {str(p.relative_to(ROOT)).replace('\\', '/'): sha(p) for p in paths}
    identity = json.dumps(sources, sort_keys=True).encode()
    return dict(config=config, frozen=frozen, cases=cases, legacy=legacy, sources=sources,
                signature=hashlib.sha256(identity).hexdigest())


def bounded_path(value):
    p = (ROOT / value).resolve()
    if ROOT not in p.parents:
        raise ValueError('output path must be inside workspace')
    return p


class RSSSampler:
    def __init__(self, interval=.02):
        self.interval = interval
        self.peak = 0
        self.stop_event = threading.Event()
        self.thread = None

    def sample(self):
        self.peak = max(self.peak, psutil.Process().memory_info().rss)

    def __enter__(self):
        self.sample()
        def run():
            while not self.stop_event.wait(self.interval):
                self.sample()
        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop_event.set()
        self.thread.join()
        self.sample()


@contextmanager
def execution_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    lock = root / 'execution.lock'
    if lock.exists():
        pid = int(lock.read_text())
        if psutil.pid_exists(pid):
            raise RuntimeError(f'run is already active in process {pid}')
        lock.unlink()  # Only a verified stale single lock file, never a directory.
    with lock.open('x') as f:
        f.write(str(os.getpid()))
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


class Counts:
    fields = {'generated_packets': 'packet_generated', 'dropped_packets': 'packet_dropped',
              'completed_packets': 'packet_completed', 'attempted': 'attempted',
              'transmitted': 'transmitted', 'contention_lost': 'contention_lost',
              'access_violations': 'pu_access_violation', 'busy_channel_slots': 'pu_busy_channels',
              'physical_violations': 'pu_violation_per_channel'}

    def __init__(self):
        self.values = {k: 0 for k in self.fields}
        self.values.update(total_served_bits=0., slots=0)

    def add(self, record):
        for k, field in self.fields.items():
            self.values[k] += int(np.sum(record[field]))
        self.values['total_served_bits'] += float(np.sum(record['served_bits']))
        self.values['slots'] += 1

    def result(self, n, slot_ms=1):
        v = self.values
        return {**v, 'unfinished_packets': max(v['generated_packets'] - v['dropped_packets'] - v['completed_packets'], 0),
                'per_vt_goodput_mbps': v['total_served_bits'] / max(v['slots'] * slot_ms / 1000, 1e-12) / 1e6 / n,
                'plr': v['dropped_packets'] / max(v['generated_packets'], 1),
                'pu_access_violation_rate': v['access_violations'] / max(v['transmitted'], 1),
                'contention_loss_rate': v['contention_lost'] / max(v['attempted'], 1),
                'pu_active_violation_rate': v['physical_violations'] / max(v['busy_channel_slots'], 1)}


def trace(case, seed, slots, split):
    return generate_multi_vehicle_trace(case, int(seed), int(slots), split)


def final_seed(seed, episode):
    return 2000033 + seed * 20011 + episode * 193


def agent_for(env, seed, settings):
    return DynaESN(env.trace.num_channels, env.trace.num_vehicles, seed, env.state_features, settings,
                   env.action_mask_thresholds)


def save_checkpoint(path, agent, env, signature, elapsed):
    path = Path(path)
    dynamic = {k: v for k, v in env.__dict__.items() if k not in ['trace', 'config']}
    payload = dict(signature=signature, agent=agent, environment=dynamic,
                   trace_hash=env.trace.trace_hash(), elapsed=elapsed)
    serialized = pickle.dumps(payload, protocol=5)
    header = json.dumps(dict(format='cvn_dyna_checkpoint_v1', signature=signature,
                             payload_sha256=hashlib.sha256(serialized).hexdigest())).encode()
    temp = path.with_name(path.name + '.tmp')
    path.parent.mkdir(parents=True, exist_ok=True)
    # Digest and payload commit in ONE atomic replace. The readable sidecar is
    # informational, so interruption between data/sidecar writes is recoverable.
    temp.write_bytes(header + b'\n' + serialized)
    os.replace(temp, path)
    write_json(path.with_suffix('.sha256.json'), dict(sha256=sha(path), signature=signature))


def load_checkpoint(path, env, signature):
    # Only internally generated, hash-checked local checkpoints are deserialized.
    path = Path(path)
    raw = path.read_bytes()
    try:
        header_bytes, serialized = raw.split(b'\n', 1)
        header = json.loads(header_bytes)
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError('checkpoint integrity/header mismatch') from exc
    if (header.get('format') != 'cvn_dyna_checkpoint_v1' or header['signature'] != signature
            or header['payload_sha256'] != hashlib.sha256(serialized).hexdigest()):
        raise ValueError('checkpoint integrity/source mismatch')
    payload = pickle.loads(serialized)
    if payload['signature'] != signature or payload['trace_hash'] != env.trace.trace_hash():
        raise ValueError('checkpoint belongs to a different trace or implementation')
    env.__dict__.update(payload['environment'])
    return payload['agent'], payload['elapsed']


def evaluate(agent, case, traces):
    snapshot = agent.snapshot()
    runtime_before = agent.runtime_hash()
    before = agent.parameter_hash()
    combined = Counts()
    rows = []
    timings = []
    try:
        agent.eval_mode = True
        for episode, tr in enumerate(traces):
            env = MultiVehicleAccessEnv(tr, case)
            obs, infos = env.reset()
            agent.reset_episode()
            counts = Counts()
            done = False
            while not done:
                start = time.perf_counter_ns()
                actions = agent.select_actions(obs, infos)
                timings.append((time.perf_counter_ns() - start) / 1e6)
                if any(not i['action_mask'][a] for i, a in zip(infos, actions)):
                    raise AssertionError('evaluation selected invalid action')
                obs, _, done, record = env.step(actions)
                infos = env.agent_infos()
                counts.add(record)
                combined.add(record)
            row = counts.result(tr.num_vehicles)
            row.update(episode=episode, trace_hash=tr.trace_hash(), physical_trace_hash=tr.physical_trace_hash(), seed=tr.seed)
            rows.append(row)
        if before != agent.parameter_hash():
            raise AssertionError('evaluation changed parameters')
    finally:
        agent.restore(snapshot)
    if runtime_before != agent.runtime_hash():
        raise AssertionError('evaluation did not restore complete agent runtime')
    result = combined.result(agent.n)
    result.update(evaluation_parameters_frozen=True, evaluation_runtime_restored=True,
                  inference_batch_size=agent.n, inference_batch_mean_ms=float(np.mean(timings)),
                  inference_batch_p95_ms=float(np.quantile(timings, .95)))
    return result, rows


def inference_probe(agent, obs, infos, repetitions=500, environment=None):
    result = {}
    for batch in [1, agent.n]:
        a = agent.clone()
        a.n = batch
        a.hq = np.zeros((batch, a.hq.shape[1]))
        a.he = np.zeros_like(a.hq)
        a.eval_mode = True
        a.last = None
        for _ in range(20):
            a.select_actions(obs[:batch], infos[:batch])
        measurements = []
        for _ in range(repetitions):
            t = time.perf_counter_ns()
            a.select_actions(obs[:batch], infos[:batch])
            measurements.append((time.perf_counter_ns() - t) / 1e6)
        result[f'batch_{batch}'] = dict(mean_ms=float(np.mean(measurements)), p95_ms=float(np.quantile(measurements, .95)),
                                       repetitions=repetitions, scope='codec+ESN_update+readout+mask+selection')
    if environment is not None:
        a = agent.clone()
        a.eval_mode = True
        a.reset_episode()
        measurements, preparation = [], []
        for index in range(repetitions + 20):
            start = time.perf_counter_ns()
            prepared_obs = environment._observations()
            prepared_infos = environment.agent_infos()
            after_prepare = time.perf_counter_ns()
            a.select_actions(prepared_obs, prepared_infos)
            stop = time.perf_counter_ns()
            if index >= 20:
                preparation.append((after_prepare - start) / 1e6)
                measurements.append((stop - start) / 1e6)
        result['complete_10_vt_decision'] = dict(mean_ms=float(np.mean(measurements)),
            p95_ms=float(np.quantile(measurements, .95)), repetitions=repetitions,
            preparation_mean_ms=float(np.mean(preparation)),
            scope='all-10-VT state construction+mask construction+codec+ESN+readout+selection; excludes environment step/BS prediction/link')
    return result


def _combined_hash(values):
    return hashlib.sha256('|'.join(values).encode()).hexdigest()[:16]


def historical_audit(ctx, progress=None):
    with (ctx['legacy'] / 'tables/final_checkpoint_results.csv').open(encoding='utf-8-sig', newline='') as f:
        old = list(csv.DictReader(f))
    checks = []
    for scenario, case in ctx['cases']:
        for seed in ctx['config']['seeds']:
            expected = next(r for r in old if r['scenario'] == scenario and int(r['seed']) == seed)
            tr = trace(case, seed, 30000, 'rl_train')
            actual = dict(train_trace_hash=tr.trace_hash(), train_physical_trace_hash=tr.physical_trace_hash())
            env = MultiVehicleAccessEnv(tr, case)
            obs, _ = env.reset()
            if obs.shape != (10, int(expected['observation_dimension'])):
                raise AssertionError('historical schema mismatch')
            if '|'.join(env.state_features) != expected['state_feature_signature']:
                raise AssertionError('historical feature order mismatch')
            del env, tr, obs
            full_hashes, physical_hashes = [], []
            theta_h, dqi_h, mask_h = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
            for episode in range(5):
                tr = trace(case, final_seed(seed, episode), 5000, f'rl_final_eval_{episode}')
                full_hashes.append(tr.trace_hash())
                physical_hashes.append(tr.physical_trace_hash())
                if not np.all(tr.theta_input_cutoff_slot < np.arange(tr.slots)):
                    raise AssertionError('noncausal theta source')
                # These fields are independent of policy/queue, exactly as old raw audit.
                theta_h.update(np.ascontiguousarray(np.repeat(tr.theta[:, None, :], 10, axis=1), dtype=np.float64).tobytes())
                dqi_h.update(np.ascontiguousarray(np.repeat(tr.fresh_dqi[:, None, :], 10, axis=1), dtype=np.float64).tobytes())
                raw = np.ones((5000, 10, 1 + 2 * tr.num_channels), dtype=bool)
                raw[:, :, 1::2] = (tr.sensing_idle > .5) & (tr.theta[:, None, :] > .35)
                raw[:, :, 2::2] = (tr.power_cap > .2) & (tr.theta[:, None, :] > .2)
                mask_h.update(raw.tobytes())
                del tr, raw
            actual.update(evaluation_trace_hash=_combined_hash(full_hashes),
                          evaluation_physical_trace_hash=_combined_hash(physical_hashes),
                          theta_observation_hash=theta_h.hexdigest()[:16], dqi_observation_hash=dqi_h.hexdigest()[:16],
                          raw_action_mask_hash=mask_h.hexdigest()[:16])
            matched = {key: str(value) == expected[key] for key, value in actual.items()}
            row = dict(scenario=scenario, training_seed=seed, matched=matched, actual=actual,
                       passed=all(matched.values()))
            checks.append(row)
            if progress:
                progress(len(checks), row)
            gc.collect()
    return dict(passed=all(r['passed'] for r in checks), groups=len(checks), traces_checked=60, checks=checks,
                historical_source_snapshot_available=False, direct_historical_append_certified=False,
                limitation='Exact trace/guidance/raw-mask identity checked; historical executable source not archived. Candidate row remains separate.')


def _tree_size(root):
    return sum(p.stat().st_size for p in root.rglob('*') if p.is_file())


def resource_check(ctx):
    r = ctx['config']['resources']
    if psutil.virtual_memory().available / 2**20 < r['minimum_available_memory_mib']:
        raise RuntimeError('insufficient available memory; retry after freeing memory')
    if shutil.disk_usage(ROOT).free / 2**20 < r['minimum_free_disk_mib']:
        raise RuntimeError('insufficient free disk for bounded run')


def preflight(ctx, root):
    resource_check(ctx)
    if (root / 'preflight_passed.json').exists():
        raise ValueError('preflight already frozen; use verify or a separate diagnostic root')
    started = time.perf_counter()
    write_json(root / 'progress.json', dict(stage='tests', state='running', signature=ctx['signature']))
    with (root / 'tests.log').open('w', encoding='utf-8') as out:
        code = subprocess.call([sys.executable, '-m', 'pytest', 'tests/test_dyna_esn_v1.py', '-q'],
                               cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
    if code:
        raise RuntimeError('behavior tests failed; see tests.log')
    with RSSSampler(ctx['config']['resources']['rss_sample_seconds']) as rss:
        def progress(index, row):
            write_json(root / 'progress.json', dict(stage='historical_identity', state='running', groups=index, total=10,
                                                   scenario=row['scenario'], training_seed=row['training_seed']))
            print(f'[preflight] historical group {index}/10 passed={row["passed"]}', flush=True)
        history = historical_audit(ctx, progress)
        write_json(root / 'historical_identity.json', history)
        if not history['passed']:
            raise AssertionError('historical input identity mismatch; inspect historical_identity.json')
        episodes = []
        for index, (scenario, case) in enumerate(ctx['cases']):
            seed = ctx['config']['preflight']['seed']
            tr = trace(case, seed, 500, 'dyna_preflight_train')
            env = MultiVehicleAccessEnv(tr, case)
            obs, infos = env.reset()
            agent = agent_for(env, seed, ctx['config']['settings'])
            initial = agent.parameter_hash()
            model_initial, q_initial = agent.we.copy(), agent.wq.copy()
            write_json(root / 'progress.json', dict(stage='real_block', state='running', scenario=scenario, epochs=100))
            t = time.perf_counter()
            done = False
            while not done:
                actions = agent.select_actions(obs, infos)
                obs, reward, done, _ = env.step(actions)
                infos = env.agent_infos()
                agent.observe(actions, reward, obs, done, infos)
            diag = agent.train_block()
            elapsed = time.perf_counter() - t
            if initial == agent.parameter_hash() or np.array_equal(model_initial, agent.we) or np.array_equal(q_initial, agent.wq):
                raise AssertionError('preflight failed to train both readouts')
            if agent.unique_real_seen != 5000 or agent.generated != 500000 or not agent.accepted:
                raise AssertionError('Dyna transition/generation/filtering counters inconsistent')
            cp = root / f'{scenario}_latest.pkl'
            save_checkpoint(cp, agent, env, ctx['signature'], elapsed)
            fresh = MultiVehicleAccessEnv(tr, case)
            fresh.reset()
            restored, restored_elapsed = load_checkpoint(cp, fresh, ctx['signature'])
            if restored.runtime_hash() != agent.runtime_hash() or fresh.t != env.t or restored_elapsed != elapsed:
                raise AssertionError('real checkpoint round-trip mismatch')
            ev = trace(case, seed + 100, 128, 'dyna_preflight_eval')
            result, episode_rows = evaluate(agent, case, [ev])
            probe_env = MultiVehicleAccessEnv(ev, case)
            probe_obs, probe_infos = probe_env.reset()
            costs = inference_probe(agent, probe_obs, probe_infos, environment=probe_env)
            row = dict(scenario=scenario, passed=True, training_seconds=elapsed, diagnostics=diag,
                       evaluation=result, inference=costs, parameters=agent.parameters(), checkpoint_bytes=cp.stat().st_size)
            episodes.append(row)
            write_json(root / f'{scenario}_probe.json', row)
            print(f'[preflight] {scenario} real 500-slot/100-epoch block completed in {elapsed:.2f}s', flush=True)
            del env, fresh, tr, agent, restored, probe_env, ev
            gc.collect()
    if context()['signature'] != ctx['signature']:
        raise RuntimeError('implementation/source changed during preflight')
    # Peak trace allocation is one-at-a-time; no long trajectory/replay artifact retention.
    estimated_model_bytes = max(r['checkpoint_bytes'] for r in episodes) * 20
    estimated_log_bytes = 10 * 60 * 5000
    projected_mib = (estimated_model_bytes + estimated_log_bytes) / 2**20 + 32
    if projected_mib > ctx['config']['resources']['maximum_run_disk_mib'] or rss.peak / 2**20 > ctx['config']['resources']['maximum_rss_mib']:
        raise RuntimeError('measured resource budget exceeded')
    result = dict(passed=True, signature=ctx['signature'], sources=ctx['sources'], tests_passed=True,
                  real_training_instances=2, real_training_joint_slots=1000, formal_training_started=False,
                  real_epochs_per_instance=100, historical_identity_passed=True,
                  historical_source_snapshot_available=False, direct_historical_append_certified=False,
                  sampled_process_rss_peak_mib=rss.peak / 2**20, rss_interval_seconds=.02,
                  gpu_used=False, vram_peak_mib=None, preflight_disk_mib=_tree_size(root) / 2**20,
                  projected_formal_disk_mib_with_reserve=projected_mib,
                  projected_formal_training_seconds=sum(r['training_seconds'] for r in episodes) * 60 * 5,
                  estimates_are_not_guarantees=True, wall_seconds=time.perf_counter() - started, probes=episodes,
                  hardware=dict(platform=platform.platform(), processor=platform.processor(), numpy=np.__version__, cpu_count=os.cpu_count()),
                  display_identity='adapted fixed-duration; historical generated guidance; standalone candidate row')
    write_json(root / 'preflight_passed.json', result)
    write_json(root / 'progress.json', dict(stage='preflight', state='complete', signature=ctx['signature']))
    return result


def verify(ctx, preflight_root):
    report = read_json(preflight_root / 'preflight_passed.json')
    if not report['passed'] or report['signature'] != ctx['signature'] or report['sources'] != ctx['sources']:
        raise ValueError('preflight missing/failed or source drift; rerun in isolated preflight root')
    return report


def run(ctx, root, preflight_root):
    verify(ctx, preflight_root)
    resource_check(ctx)
    identity = root / 'run_identity.json'
    if identity.exists() and read_json(identity)['signature'] != ctx['signature']:
        raise ValueError('existing run uses different implementation; do not overwrite')
    total_tasks = len(ctx['cases']) * len(ctx['config']['seeds'])
    training_slots = ctx['config']['training_slots']
    evaluation_slots = ctx['config']['evaluation_slots']
    evaluation_episodes = ctx['config']['evaluation_episodes']
    total_blocks = int(np.ceil(training_slots / ctx['config']['settings']['block_slots']))
    write_json(identity, dict(signature=ctx['signature'], sources=ctx['sources'], config=ctx['config'],
                              formal_training_instances=total_tasks, comparison='candidate Dyna row; not auto-merged historical ranking'))
    results = []
    with RSSSampler() as rss:
        for scenario, case in ctx['cases']:
            for seed in ctx['config']['seeds']:
                if context()['signature'] != ctx['signature']:
                    raise ValueError('source changed during run; last completed block remains resumable under its frozen version')
                task = f'{scenario}_seed{seed}'
                directory = root / 'tasks' / task
                directory.mkdir(parents=True, exist_ok=True)
                final = directory / 'final_metrics.json'
                if final.exists():
                    row = read_json(final)
                    if row['signature'] != ctx['signature']:
                        raise ValueError('completed task provenance mismatch')
                    results.append(row)
                    continue
                tr = trace(case, seed, training_slots, 'rl_train')
                env = MultiVehicleAccessEnv(tr, case)
                obs, infos = env.reset()
                checkpoint = directory / 'latest.pkl'
                if checkpoint.exists():
                    agent, elapsed = load_checkpoint(checkpoint, env, ctx['signature'])
                    obs, infos = env._observations(), env.agent_infos()
                else:
                    agent, elapsed = agent_for(env, seed, ctx['config']['settings']), 0.
                while env.t < tr.slots:
                    t = time.perf_counter()
                    stop = min(env.t + ctx['config']['settings']['block_slots'], tr.slots)
                    while env.t < stop:
                        actions = agent.select_actions(obs, infos)
                        obs, rewards, done, _ = env.step(actions)
                        infos = env.agent_infos()
                        agent.observe(actions, rewards, obs, done, infos)
                    diag = agent.train_block()
                    elapsed += time.perf_counter() - t
                    save_checkpoint(checkpoint, agent, env, ctx['signature'], elapsed)
                    with (directory / 'blocks.jsonl').open('a', encoding='utf-8') as f:
                        f.write(json.dumps(diag, allow_nan=False) + '\n')
                    progress = dict(stage='train', state='running', task=task, joint_slots=env.t, total_joint_slots=training_slots,
                                    block=agent.blocks, total_blocks=total_blocks, completed_tasks=len(results), total_tasks=total_tasks,
                                    task_training_seconds=elapsed, sampled_rss_peak_mib=rss.peak / 2**20)
                    write_json(root / 'progress.json', progress)
                    print(f'[train] {task} block {agent.blocks}/{total_blocks} slots {env.t}/{training_slots} seconds {elapsed:.1f}', flush=True)
                    if rss.peak / 2**20 > ctx['config']['resources']['maximum_rss_mib'] or _tree_size(root) / 2**20 > ctx['config']['resources']['maximum_run_disk_mib']:
                        raise RuntimeError('resource limit exceeded; last block checkpoint saved')
                save_checkpoint(directory / 'final_model.pkl', agent, env, ctx['signature'], elapsed)
                del tr, env
                gc.collect()
                write_json(root / 'progress.json', dict(stage='evaluation', state='running', task=task, completed_tasks=len(results), total_tasks=total_tasks))
                # Generator allows each physical evaluation trace to be freed before the next.
                eval_traces = (trace(case, final_seed(seed, ep), evaluation_slots, f'rl_final_eval_{ep}') for ep in range(evaluation_episodes))
                metrics, episodes = evaluate(agent, case, eval_traces)
                write_csv(directory / 'episodes.csv', episodes)
                probe_env = MultiVehicleAccessEnv(trace(case, final_seed(seed, 0), evaluation_slots, 'rl_final_eval_0'), case)
                probe_obs, probe_infos = probe_env.reset()
                costs = inference_probe(agent, probe_obs, probe_infos, environment=probe_env)
                write_json(directory / 'inference_cost.json', costs)
                del probe_env
                row = dict(signature=ctx['signature'], scenario=scenario, training_seed=seed, agent=agent.name,
                           training_joint_slots=training_slots, training_seconds=elapsed, **metrics,
                           **agent.parameters(), model_samples=agent.generated, accepted_samples=agent.accepted,
                           unique_real_transitions=agent.unique_real_seen, direct_historical_append_certified=False,
                           inference_local_agent_mean_ms=costs['batch_1']['mean_ms'],
                           inference_local_agent_p95_ms=costs['batch_1']['p95_ms'],
                           inference_complete_10_vt_mean_ms=costs['complete_10_vt_decision']['mean_ms'],
                           inference_complete_10_vt_p95_ms=costs['complete_10_vt_decision']['p95_ms'])
                write_json(final, row)
                results.append(row)
                write_csv(root / 'tables/per_seed.csv', results)
                del agent
                gc.collect()
        columns = ['per_vt_goodput_mbps', 'plr', 'pu_access_violation_rate', 'contention_loss_rate']
        table = []
        for scenario, _ in ctx['cases']:
            group = [r for r in results if r['scenario'] == scenario]
            row = dict(scenario=scenario, method=ctx['config']['agent'], training_seeds=len(group),
                       uncertainty='sample SD over training seeds', historical_append_certified=False)
            for col in columns:
                values = [r[col] for r in group]
                row[col + '_mean'] = float(np.mean(values))
                row[col + '_sd'] = float(np.std(values, ddof=1)) if len(values) > 1 else None
            table.append(row)
        write_csv(root / 'tables/dyna_candidate_row.csv', table)
    if context()['signature'] != ctx['signature'] or len(results) != total_tasks:
        raise ValueError('completion/source mismatch')
    result = dict(passed=True, completed_tasks=len(results), signature=ctx['signature'],
                  sampled_process_rss_peak_mib=rss.peak / 2**20, disk_mib=_tree_size(root) / 2**20,
                  direct_historical_append_certified=False)
    write_json(root / 'completion.json', result)
    write_json(root / 'progress.json', dict(stage='complete', state='complete', completed_tasks=total_tasks, total_tasks=total_tasks))
    return result
