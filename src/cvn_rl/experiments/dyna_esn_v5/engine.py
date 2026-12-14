"""Dyna B training only; original historical rows are read-only evidence."""
from __future__ import annotations

import csv
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from cvn_rl.experiments.dyna_esn_v1 import engine as base
from cvn_rl.experiments.dyna_esn_v4 import engine as previous, checkpoint
from cvn_rl.experiments.dyna_esn_v4.agents import Controller
from cvn_rl.experiments.dyna_esn_v4.evaluation import stability
from cvn_rl.simulation.multi_env import MultiVehicleAccessEnv
from .evaluation import (ArchitectureProxy, assert_architecture, final_specs, validation_specs,
                         score, state_pool, paired_cost)

ROOT = base.ROOT
CONFIG = ROOT / 'configs/r2c3_dyna_esn_legacy_append_v5.json'
DESIGN = previous.DESIGN
TABLE = ROOT / 'output/pdf/e4_n10_merged_table/table_v_vi_merged_random_priority_data.csv'
METHOD = 'dyna_esn_B'
METRICS = previous.METRICS
LIMITATION = 'Historical executable snapshot unavailable; substantive protocol checked; reused benchmark, not unseen confirmation.'


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def context():
    cfg, old = base.read_json(CONFIG), previous.context()
    previous.verify(old, ROOT / old['config']['preflight_root'])
    if old['signature'] != cfg['frozen_v4_signature']:
        raise ValueError('protected v4 source drift')
    if (cfg['training_methods'] != [METHOD] or cfg['training_seeds'] != [1, 2, 3, 4, 5]
            or cfg['training_slots'] != 30000 or cfg['algorithm_variant'] != 'readout_free_B_unchanged'
            or cfg['paper_table_writeback'] or cfg['efficiency']['esn_gradient_updates_allowed'] != 0):
        raise ValueError('unregistered v5 scope')
    f = cfg['final_evaluation']
    if (f['warmup_slots'] != 0 or f['trace_slots'] != 5000 or f['scored_slots'] != 5000
            or f['episode_indices'] != list(range(5)) or f['episodes'] != 5
            or f['split_template'] != 'rl_final_eval_{episode}'
            or f['seed_formula'] != dict(base=2000033, training_seed_multiplier=20011, episode_multiplier=193)):
        raise ValueError('legacy final protocol changed')
    legacy = ROOT / cfg['historical_run']
    if (base.sha(legacy / 'config.frozen.json') != cfg['historical_config_sha256']
            or base.sha(legacy / 'tables/final_checkpoint_results.csv') != cfg['historical_results_sha256']):
        raise ValueError('historical data drift')
    prior = base.read_json(ROOT / cfg['prior_historical_identity'])
    if not prior['passed'] or prior['traces_checked'] != 60 or prior['groups'] != 10:
        raise ValueError('historical input audit unavailable')
    paths = [CONFIG, DESIGN / 'execution_scope_v5_20261018.md',
        DESIGN / 'experiment_contract_v5_legacy_append_20261018.md',
        DESIGN / 'implementation_plan_v5_legacy_append_20261018.md',
        ROOT / cfg['prior_historical_identity'], TABLE,
        TABLE.with_name('table_v_vi_merged_random_priority.tex'),
        TABLE.with_name('table_v_vi_merged_random_priority_manifest.json'),
        ROOT / 'scripts/dyna_esn_legacy_append_v5.py', ROOT / 'tests/test_dyna_esn_v5.py']
    paths += sorted(Path(__file__).parent.glob('*.py'))
    sources = {**old['sources'], **{p.relative_to(ROOT).as_posix(): base.sha(p) for p in paths}}
    signature = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    return dict(config=cfg, settings=old['settings'], cases=old['cases'], sources=sources,
                signature=signature, runtime=old['runtime'], legacy=legacy)


def validate_roots(ctx, root, pf):
    previous.validate_roots(ctx, root, pf)
    old = base.read_json(previous.CONFIG)
    for target in (Path(root).resolve(), Path(pf).resolve()):
        for key in ('result_root', 'preflight_root'):
            protected = (ROOT / old[key]).resolve()
            if target == protected or target in protected.parents or protected in target.parents:
                raise ValueError('output overlaps protected v4 artifacts')
        if target == TABLE.parent or TABLE.parent in target.parents or target in TABLE.parent.parents:
            raise ValueError('output overlaps protected paper table')


def verify(ctx, pf):
    return previous.verify(ctx, pf)


def compatibility(ctx, progress=None):
    """Fresh 60-trace audit, exact old displayed rows, schema and pooling evidence."""
    old = base.context()
    history = base.historical_audit(old, progress)
    if not history['passed']:
        raise AssertionError('substantive historical input mismatch')
    raw = read_csv(ctx['legacy'] / 'tables/final_checkpoint_results.csv')
    table = read_csv(TABLE)
    mappings = [('goodput', 'served_goodput_mbps', .1), ('plr', 'plr', 100.),
        ('pu_access_violation', 'pu_access_violation_rate', 100.),
        ('contention_loss', 'contention_loss_rate', 100.)]
    for row in table:
        group = [r for r in raw if r['agent'] == row['agent'] and row['regime'] in r['scenario']]
        if len(group) != int(row['seed_count']):
            raise AssertionError('old row seed count mismatch')
        for prefix, source, scale in mappings:
            values = np.asarray([float(r[source]) * scale for r in group])
            for suffix, actual in [('mean', np.mean(values)), ('sd', np.std(values, ddof=1))]:
                if not np.isclose(float(row[prefix + '_' + suffix]), actual, rtol=1e-12, atol=1e-12):
                    raise AssertionError('old displayed statistic differs: ' + prefix)
    schemas = []
    for scenario, case in ctx['cases']:
        env = MultiVehicleAccessEnv(base.trace(case, 1, 2, 'v5_schema'), case)
        obs, _ = env.reset()
        rows = [r for r in raw if r['scenario'] == scenario and r['agent'] == 'proposed_esn_ddqn']
        expected = ctx['config']['historical_esn_architecture'][scenario]
        for row in rows:
            if (int(row['observation_dimension']) != obs.shape[1]
                    or row['state_feature_signature'] != '|'.join(env.state_features)
                    or int(row['trainable_parameter_count']) != expected['trainable']
                    or int(row['fixed_reservoir_parameter_count']) != expected['fixed_reservoir']
                    or row['underlay_rate_model'] != case.get('underlay_rate_model', 'legacy_v1')
                    or row['mask_policy_version'] != env.mask_policy_version):
                raise AssertionError('historical execution/schema mismatch')
        schemas.append(dict(scenario=scenario, observation_dim=obs.shape[1], features=env.state_features,
            mask=env.mask_policy_version, underlay_rate_model=case.get('underlay_rate_model', 'legacy_v1'),
            raw_reward=case['reward'], terminal='last trace slot terminal; recurrent reset per episode',
            mac='smallest pre-generated random priority, one winner per channel',
            guidance='historical generated Full; causal cutoff verified in trace audit'))
    return dict(passed=True, historical_inputs=history, old_displayed_rows_checked=len(table), schemas=schemas,
        historical_executable_snapshot_available=False, direct_historical_append_certified=False,
        review_status='substantive_checks_passed_candidate_append_for_review', remaining_limitation=LIMITATION)


def ensure_evaluation(ctx, directory, agent, case, phase):
    cfg = ctx['config']
    path = directory / (f'validation_{agent.env_steps:05d}.json' if phase == 'validation' else 'final_evaluation.json')
    specs = validation_specs(cfg) if phase == 'validation' else final_specs(cfg, agent.seed)
    if path.exists():
        saved = base.read_json(path)
        if (saved['signature'] != ctx['signature'] or saved['parameter_hash'] != agent.parameter_hash()
                or saved['joint_slots'] != agent.env_steps or saved['episode_specs'] != specs):
            raise ValueError('evaluation identity mismatch')
        return saved
    tick = time.perf_counter()
    result = score(agent, case, specs)
    result.update(signature=ctx['signature'], joint_slots=agent.env_steps, phase=phase,
                  episode_specs=specs, evaluation_seconds=time.perf_counter() - tick)
    base.write_json(path, result)
    return result


def check_complete(ctx, directory):
    saved = base.read_json(directory / 'complete.json')
    if saved['signature'] != ctx['signature'] or saved['method'] != METHOD:
        raise ValueError('completed task identity changed')
    for relative, digest in saved['artifact_hashes'].items():
        if base.sha(directory / relative) != digest:
            raise ValueError('completed scientific artifact changed: ' + relative)
    return saved


def train_task(ctx, root, scenario, case, seed, method=METHOD, progress=None, budget=None):
    if method != METHOD:
        raise ValueError('v5 training whitelist permits Dyna B only')
    cfg, signature = ctx['config'], ctx['signature']
    name = previous.task_name(scenario, seed, METHOD)
    directory = root / 'tasks' / name
    directory.mkdir(parents=True, exist_ok=True)
    active = directory / 'active.pkl.gz'
    if (directory / 'complete.json').exists():
        result = check_complete(ctx, directory)
        active.unlink(missing_ok=True)
        return result
    tr = base.trace(case, seed, cfg['training_slots'], cfg['training_split'])
    env = MultiVehicleAccessEnv(tr, case)
    env.reset()
    if active.exists():
        restored = checkpoint.load(active, signature, name, tr.trace_hash(), require_resume=True)
        agent, elapsed = restored['agent'], restored['training_seconds']
        env.__dict__.update(restored['environment'])
        previous.commit_blocks(directory, restored)
    else:
        agent, elapsed = Controller(METHOD, env, seed, ctx['settings']), 0.
    pending = []
    while True:
        if agent.env_steps in cfg['validation_at']:
            if progress:
                progress(dict(stage='validation', task=name, joint_slots=agent.env_steps))
            ensure_evaluation(ctx, directory, agent, case, 'validation')
        if env.t == tr.slots:
            break
        tick = time.perf_counter()
        row = previous.collect_block(env, agent, min(cfg['block_slots'], tr.slots - env.t))
        elapsed += time.perf_counter() - tick
        if agent.env_steps != env.t or not agent.is_dyna:
            raise AssertionError('Dyna/environment time mismatch')
        row.update(block=env.t // cfg['block_slots'], joint_slots=env.t,
            parameter_hash=agent.parameter_hash(), cumulative_training_seconds=elapsed)
        pending.append(row)
        if env.t % cfg['checkpoint_slots'] == 0 or env.t == tr.slots:
            state = previous.state_for(agent, env, ctx, name, elapsed, pending)
            checkpoint.save(active, state)
            previous.commit_blocks(directory, state)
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
    stable = stability([base.read_json(directory / f'validation_{p:05d}.json') for p in cfg['validation_at']], cfg['stability'])
    final_policy = directory / 'final_policy.pkl.gz'
    checkpoint.save(final_policy, previous.state_for(agent, env, ctx, name, elapsed, []), compact=True)
    loaded = checkpoint.load(final_policy, signature, name, tr.trace_hash())
    if loaded['agent'].parameter_hash() != agent.parameter_hash() or loaded['resume_eligible']:
        raise AssertionError('final compact checkpoint mismatch')
    result = dict(signature=signature, task=name, scenario=scenario, training_seed=seed, method=METHOD,
        training_joint_slots=agent.env_steps, unique_real_vt_transitions=agent.env_steps * agent.n,
        training_seconds=elapsed, train_trace_hash=tr.trace_hash(), final_parameter_hash=agent.parameter_hash(),
        final_policy_sha256=base.sha(final_policy), final_metrics=final['metrics'], stability=stable,
        learning_diagnostics=agent.policy.last_block_diagnostics, **{k:v for k,v in agent.description().items() if k != 'method'})
    artifacts = [p for p in directory.rglob('*.json') if p.name != 'complete.json'] + [final_policy]
    result['artifact_hashes'] = {p.relative_to(directory).as_posix(): base.sha(p) for p in artifacts}
    base.write_json(directory / 'complete.json', result)
    active.unlink(missing_ok=True)
    return result


def historical_review(candidate_rows):
    """Keep every old cell as the original CSV string, including all SDs."""
    rows = [dict(**row, row_origin='historical_unchanged', source=TABLE.relative_to(ROOT).as_posix(),
                 source_sha256=base.sha(TABLE), remaining_limitation=LIMITATION) for row in read_csv(TABLE)]
    rows += [dict(**row, row_origin='v5_candidate', source='dyna_candidate_row.csv',
                  remaining_limitation=LIMITATION) for row in candidate_rows]
    return rows


def summarize(ctx, root):
    finals, curves, stable_rows, efficiency = [], [], [], []
    for path in sorted((root / 'tasks').glob('*/complete.json')):
        r = check_complete(ctx, path.parent)
        identity = {k:r[k] for k in ('scenario', 'training_seed', 'method')}
        finals.append(dict(**identity, **r['final_metrics'], training_seconds=r['training_seconds']))
        stable_rows.append(dict(**identity, **r['stability']))
        for p in sorted(path.parent.glob('validation_*.json')):
            v = base.read_json(p)
            curves.append(dict(**identity, joint_slots=v['joint_slots'], **v['metrics']))
        cost_path = path.parent / 'efficiency.json'
        if cost_path.exists():
            cost = base.read_json(cost_path)
            if cost['signature'] != ctx['signature'] or cost['dyna_parameter_hash'] != r['final_parameter_hash']:
                raise ValueError('efficiency identity mismatch')
            for row in cost['rows']:
                flat = {k:v for k,v in row.items() if not isinstance(v, dict)}
                for scope in ('local_decision', 'policy_only'):
                    flat.update({scope + '_' + k:v for k,v in row[scope].items()})
                efficiency.append(dict(scenario=r['scenario'], training_seed=r['training_seed'], **flat))
    candidate = []
    for scenario, _ in ctx['cases']:
        group = [r for r in finals if r['scenario'] == scenario]
        if not group:
            continue
        row = dict(regime='competitive' if 'competitive' in scenario else 'abundant', agent=METHOD,
                   controller='Dyna-ESN (adapted B)', seed_count=len(group),
                   review_status='candidate_complete' if len(group) == len(ctx['config']['training_seeds']) else 'incomplete_do_not_publish')
        for prefix, metric, scale in [('goodput','per_vt_goodput_mbps',1.), ('plr','plr',100.),
                ('pu_access_violation','pu_access_violation_rate',100.), ('contention_loss','contention_loss_rate',100.)]:
            values = [r[metric] * scale for r in group]
            row[prefix + '_mean'] = float(np.mean(values))
            row[prefix + '_sd'] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        candidate.append(row)
    for name, rows in [('dyna_per_seed', finals), ('dyna_candidate_row', candidate),
        ('historical_comparison_review', historical_review(candidate)), ('efficiency_comparison', efficiency),
        ('learning_curve', curves), ('stability', stable_rows)]:
        base.write_csv(root / 'tables' / (name + '.csv'), rows)
    return finals, efficiency


def efficiency(ctx, root, pf, progress=None):
    verify(ctx, pf)
    for scenario, case in ctx['cases']:
        pool = state_pool(case, ctx['config']['efficiency'])
        for seed in ctx['config']['training_seeds']:
            name = previous.task_name(scenario, seed, METHOD)
            directory = root / 'tasks' / name
            if not (directory / 'complete.json').exists():
                raise ValueError('efficiency requires completed Dyna checkpoint: ' + name)
            result = check_complete(ctx, directory)
            path = directory / 'efficiency.json'
            if path.exists():
                saved = base.read_json(path)
                if (saved['signature'] != ctx['signature'] or saved['pool_hash'] != pool[2]['pool_hash']
                        or saved['dyna_parameter_hash'] != result['final_parameter_hash']):
                    raise ValueError('saved efficiency source/pool mismatch')
                continue
            if progress:
                progress(dict(stage='efficiency', task=name))
            state = checkpoint.load(directory / 'final_policy.pkl.gz', ctx['signature'], name)
            proxy = ArchitectureProxy(pool[0], seed)
            assert_architecture(proxy, ctx['config']['historical_esn_architecture'][scenario], pool[0]._observations().shape[1])
            cost = paired_cost(state['agent'], proxy, pool, ctx['config']['efficiency'])
            cost.update(signature=ctx['signature'], dyna_parameter_hash=result['final_parameter_hash'])
            base.write_json(path, cost)
            del state, proxy
        del pool
        gc.collect()
    _, rows = summarize(ctx, root)
    if len(rows) != 20:
        raise AssertionError('efficiency matrix incomplete')
    return dict(passed=True, signature=ctx['signature'], efficiency_rows=len(rows),
                esn_training_joint_slots=0, ddqn_training_joint_slots=0)


def run(ctx, root, pf):
    verify(ctx, pf)
    base.resource_check(ctx)
    identity = root / 'run_identity.json'
    if identity.exists() and base.read_json(identity)['signature'] != ctx['signature']:
        raise ValueError('existing run source mismatch')
    base.write_json(identity, {k:ctx[k] for k in ('signature','sources','runtime','config','settings')})
    audit = base.read_json(pf / 'compatibility.json')
    if not audit['passed']:
        raise ValueError('substantive compatibility failed')
    base.write_json(root / 'compatibility.json', audit)
    completed, total, started = 0, 10, time.perf_counter()
    with base.RSSSampler(ctx['config']['resources']['rss_sample_seconds']) as rss:
        def progress(row):
            base.write_json(root / 'progress.json', dict(state='running', signature=ctx['signature'],
                completed_tasks=completed, total_tasks=total, **row))
        for scenario, case in ctx['cases']:
            for seed in ctx['config']['training_seeds']:
                if context()['signature'] != ctx['signature']:
                    raise ValueError('source drift during training')
                result = train_task(ctx, root, scenario, case, seed, progress=progress,
                    budget=lambda:previous.check_budget(ctx, root, rss))
                completed += 1
                summarize(ctx, root)
                print(f'[v5] complete {completed}/{total}: {result["task"]}; Gvt={result["final_metrics"]["per_vt_goodput_mbps"]:.3f}', flush=True)
                del result
                gc.collect()
        efficiency(ctx, root, pf, progress)
        previous.check_budget(ctx, root, rss)
    if context()['signature'] != ctx['signature']:
        raise ValueError('source drift before completion')
    finals, costs = summarize(ctx, root)
    result = dict(passed=True, signature=ctx['signature'], completed_tasks=len(finals), total_tasks=total,
        efficiency_rows=len(costs), esn_training_joint_slots=0, ddqn_training_joint_slots=0,
        sampled_process_rss_peak_mib=rss.peak / 2**20, disk_mib=base._tree_size(root) / 2**20,
        invocation_wall_seconds=time.perf_counter() - started, direct_historical_append_certified=False,
        legacy_protocol_append_status='substantive_checks_passed_candidate_append_for_review',
        convergence_certified=False, paper_table_modified=False)
    base.write_json(root / 'completion.json', result)
    base.write_json(root / 'progress.json', dict(stage='complete', state='complete', **result))
    return result


def preflight(ctx, root):
    if (root / 'preflight_passed.json').exists():
        raise ValueError('preflight already frozen; use verify or a fresh output root')
    base.resource_check(ctx)
    work = root / 'pytest_work'
    if work.exists() or ROOT not in work.resolve().parents or root.resolve() not in work.resolve().parents:
        raise ValueError('pytest work must be fresh and inside this workspace preflight')
    base.write_json(root / 'progress.json', dict(stage='tests', state='running'))
    test_args = ['-q', '-p', 'no:cacheprovider', '-o', 'faulthandler_timeout=30', '--basetemp', str(work)]
    test_args += [f'tests/test_dyna_esn_v{i}.py' for i in range(1, 6)]
    launcher = ('import faulthandler,sys; faulthandler.dump_traceback_later(30,repeat=True); '
                'import pytest; code=pytest.main(sys.argv[1:]); '
                'faulthandler.cancel_dump_traceback_later(); raise SystemExit(code)')
    with (root / 'tests.log').open('w', encoding='utf-8') as stream:
        tested = subprocess.run([sys.executable, '-c', launcher, *test_args], cwd=ROOT,
                                stdout=stream, stderr=subprocess.STDOUT, timeout=600)
    if tested.returncode:
        raise AssertionError('test suite failed; see tests.log')
    cfg, probes, parity = ctx['config']['preflight'], [], []
    with base.RSSSampler(ctx['config']['resources']['rss_sample_seconds']) as rss:
        def audit_progress(index, row):
            base.write_json(root / 'progress.json', dict(stage='historical_identity', state='running',
                completed_groups=index, total_groups=10, scenario=row['scenario'], training_seed=row['training_seed']))
        audit = compatibility(ctx, audit_progress)
        base.write_json(root / 'compatibility.json', audit)
        from cvn_rl.multi_metrics import summarize_multi_vehicle_records
        for scenario, case in ctx['cases']:
            base.write_json(root / 'progress.json', dict(stage='real_dyna_probe', state='running', scenario=scenario))
            tr = base.trace(case, cfg['seed'], cfg['training_slots'], 'v5_real_preflight_train')
            env = MultiVehicleAccessEnv(tr, case)
            env.reset()
            agent = Controller(METHOD, env, cfg['seed'], ctx['settings'])
            initial = agent.parameter_hash()
            tick = time.perf_counter()
            diag = previous.collect_block(env, agent, cfg['training_slots'])
            seconds = time.perf_counter() - tick
            if (initial == agent.parameter_hash() or agent.env_steps != cfg['training_slots']
                    or not diag['q_gradient_updates'] or diag['model_gradient_updates'] != 2000
                    or diag['output_projections'] != 0):
                raise AssertionError('real B update protocol failed')
            path = root / 'probes' / (scenario + '.pkl.gz')
            checkpoint.save(path, previous.state_for(agent, env, ctx, scenario, seconds, []))
            restored = checkpoint.load(path, ctx['signature'], scenario, tr.trace_hash(), require_resume=True)
            if restored['agent'].runtime_hash() != agent.runtime_hash():
                raise AssertionError('real checkpoint restoration failed')
            records = []
            spec = dict(seed=cfg['evaluation_seed'], episode_index=0, split='rl_final_eval_0',
                        warmup=0, scored=cfg['evaluation_scored'])
            tick = time.perf_counter()
            evaluated = score(agent, case, [spec], record_sink=records)
            eval_seconds = time.perf_counter() - tick
            old = summarize_multi_vehicle_records(records, {}, case)
            for key in ['plr', 'pu_access_violation_rate', 'contention_loss_rate', 'pu_active_violation_rate',
                        'generated_packets', 'dropped_packets', 'completed_packets', 'unfinished_packets', 'total_served_bits']:
                if not np.isclose(evaluated['metrics'][key], old[key], rtol=1e-12, atol=1e-9):
                    raise AssertionError('zero-warmup historical aggregator differs: ' + key)
            if not np.isclose(evaluated['metrics']['per_vt_goodput_mbps'], old['served_goodput_mbps'] / 10):
                raise AssertionError('goodput aggregator differs')
            parity.append(dict(scenario=scenario, passed=True, warmup_slots=0, scored_slots=cfg['evaluation_scored']))
            ecfg = {**ctx['config']['efficiency'], 'measured_repetitions': cfg['inference_repetitions']}
            pool = state_pool(case, ecfg)
            proxy = ArchitectureProxy(pool[0], cfg['seed'])
            assert_architecture(proxy, ctx['config']['historical_esn_architecture'][scenario], env._observations().shape[1])
            cost = paired_cost(agent, proxy, pool, ecfg, dyna_weight_source='preflight_500_slot_probe_only')
            if restored['agent'].runtime_hash() != agent.runtime_hash():
                raise AssertionError('evaluation or cost changed live training state')
            probe = dict(scenario=scenario, real_training_seconds=seconds, evaluation_seconds=eval_seconds,
                checkpoint_mib=path.stat().st_size / 2**20, diagnostics=diag,
                evaluation=evaluated, efficiency=cost, resume_state_identical=True)
            probes.append(probe)
            base.write_json(root / 'probes' / (scenario + '.json'), probe)
            print(f'[v5 preflight] {scenario}: 500 real slots, 100 epochs, Q updates={diag["q_gradient_updates"]}; ESN updates=0', flush=True)
            previous.check_budget(ctx, root, rss)
            del restored, records, pool, proxy, agent, env, tr
            gc.collect()
        base.write_csv(root / 'historical_preservation_review.csv', historical_review([]))
        previous.check_budget(ctx, root, rss)
    if context()['signature'] != ctx['signature']:
        raise ValueError('source drift during preflight')
    # Explicit allocations: ten 3MiB policies, three active atomic artifacts,
    # 32MiB JSON/CSV ledgers and 32MiB headroom. No ESN replay allocation.
    projected_disk = 10 * 3 + 3 * 3 + 32 + 32
    training_estimate = sum(p['real_training_seconds'] * 30000 / cfg['training_slots'] * 5 for p in probes)
    # Include 500 warm-up slots per validation; final has no warm-up.
    evaluation_estimate = sum(p['evaluation_seconds'] / cfg['evaluation_scored'] * (6 * 2 * 2000 + 5 * 5000) * 5 for p in probes)
    result = dict(passed=True, signature=ctx['signature'], sources=ctx['sources'], runtime=ctx['runtime'],
        training_methods=[METHOD], real_training_tasks=2, planned_formal_tasks=10, complete_training_started=False,
        esn_training_joint_slots=0, ddqn_training_joint_slots=0, historical_traces_checked=60,
        zero_warmup_aggregator_parity=parity, old_rows_preserved=20,
        sampled_process_rss_peak_mib=rss.peak / 2**20, rss_scope='main process, historical audit and real probes; excludes pytest child',
        disk_mib=base._tree_size(root) / 2**20, projected_run_disk_upper_mib=projected_disk,
        projected_training_seconds=training_estimate, projected_evaluation_seconds=evaluation_estimate,
        projection_scope='short-probe linear budget estimate; not a runtime guarantee',
        direct_historical_append_certified=False,
        legacy_protocol_append_status='substantive_checks_passed_candidate_append_for_review',
        paper_table_modified=False, remaining_limitation=LIMITATION, probes=probes)
    base.write_json(root / 'preflight_passed.json', result)
    base.write_json(root / 'progress.json', dict(stage='preflight', state='complete', signature=ctx['signature']))
    return result
