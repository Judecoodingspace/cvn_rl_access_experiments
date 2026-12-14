"""Fixed 54-episode development experiment; no training entry point."""
import csv
from datetime import datetime, timedelta, timezone
import hashlib
from pathlib import Path
import time

import numpy as np
import pandas as pd

from cvn_rl.experiments.vt_pu_power_mask_pilot_v1 import engine as parent
from cvn_rl.experiments.vt_pu_robustness_v1 import protocol as original
from cvn_rl.experiments.vt_pu_robustness_v1.execution import compare_original_metrics, runtime_metadata
from cvn_rl.experiments.vt_pu_robustness_v1.policies import load_policy, state_hash
from cvn_rl.simulation.revision_physics_spec import array_hash, digest, file_hash, read_json, write_json
from .environment import VARIANTS, make_env, ContentionMetrics

ROOT = original.ROOT
DOC = original.DOC
CONFIG = ROOT / 'configs/r2_r02c01_r05c03_vt_pu_contention_pilot_v1.json'
CONTRACT = DOC / 'design/contention_pilot_contract_20261015.md'
METRICS = list(dict.fromkeys(parent.METRICS + ['requests_per_slot', 'grants_per_slot',
    'requested_channels_per_slot', 'reassigned_grants_per_slot', 'empty_usable_channels_per_slot',
    'mean_backlogged_hol_age_slots', 'jain_goodput_fairness', 'min_vehicle_goodput_mbps',
    'service_prediction_mae_bits_per_grant', 'attempted_count', 'transmission_count', 'contention_lost_count',
    'busy_channel_slots', 'ul_active_channel_slots', 'generated_packets', 'dropped_packets', 'mean_reward']))


def tasks(c):
    return [dict(task_id=f'{v}_{cid}_eval{e}_policy{p}', variant_id=v, condition_id=cid,
                 evaluation_seed=e, policy_seed=p) for cid in c['condition_ids']
            for e in c['evaluation_seeds'] for v in c['variants'] for p in c['policy_seeds']]


def context():
    c = read_json(CONFIG)
    if (c['version'] != 'vt_pu_contention_pilot_v1' or c['policy_seeds'] != [1, 3, 5]
        or c['evaluation_seeds'] != [860101, 860113, 860125]
        or c['condition_ids'] != ['reference_60', 'joint_margin_2'] or c['variants'] != VARIANTS
        or (c['warmup_slots'], c['scored_slots'], c['parent_variant'], c['margin'], c['power_floor'],
            c['overlay_theta_min'], c['underlay_theta_min'], c['coordination_overhead_ms']) != (500, 5000, 'R2', 4, .2, .5, None, 0)):
        raise ValueError('fixed contention development matrix differs')
    upstream = parent.context()
    verification = parent.read(upstream, upstream['root']/'verification.json')
    frozen = parent.read(upstream, upstream['root']/'pilot_protocol_frozen.json')
    analysis = parent.read(upstream, upstream['root']/'analysis_manifest.json')
    if not verification['passed'] or verification['episodes'] != 108:
        raise ValueError('verified 108-episode parent required')
    protected = {**upstream['protected'], **upstream['sources'], **frozen['prepared_files'], **analysis['outputs']}
    for name in ['verification.json', 'pilot_protocol_frozen.json', 'analysis_manifest.json']:
        p = upstream['root']/name; protected[str(p)] = file_hash(p)
    for task in parent.tasks(upstream['config']):
        p = upstream['root']/'episodes'/f'{task["task_id"]}.json'
        parent.read(upstream, p); protected[str(p)] = file_hash(p)
    original.verify_files(protected)
    sources = {str(p): file_hash(p) for p in [CONFIG, CONTRACT,
        ROOT/'scripts/vt_pu_contention_pilot_v1.py', ROOT/'tests/test_vt_pu_contention_pilot_v1.py',
        *sorted(Path(__file__).parent.glob('*.py'))]}
    root = (ROOT/c['output_root']).resolve()
    if root != ROOT/'results/revision_round2/r2_r02c01_r05c03_vt_pu_contention_pilot_v1':
        raise ValueError('isolated output root required')
    return dict(config=c, parent=upstream, base=upstream['base'], root=root, sources=sources,
        protected=protected, signature=digest(dict(config=c, parent_signature=upstream['signature'],
                                                 sources=sources, protected_files=protected)))


def check(ctx):
    original.verify_files(ctx['sources']); original.verify_files(ctx['protected'])


def write(ctx, path, data):
    return original.signed_write(path, ctx, data)


def read(ctx, path):
    return original.signed_read(path, ctx)


def progress(ctx, status, completed=0, **fields):
    write_json(ctx['root']/'progress.json', dict(status=status, completed=completed, total=54,
        signature=ctx['signature'], updated=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'), **fields))


def case(ctx, cid, seed):
    source, entry, theta = parent.source_case(ctx['parent'], cid, seed)
    bundle, _ = parent.cap_variant(source, entry, 4)
    trace = parent.case_trace(ctx['parent'], bundle, seed, theta)
    return bundle, trace


def trace_hash(trace):
    return array_hash({k: v for k, v in vars(trace).items() if isinstance(v, np.ndarray)})


def freeze(ctx):
    p = ctx['root']/'pilot_protocol_frozen.json'
    if p.exists():
        result = read(ctx, p); original.verify_files(result['prepared_files']); return result
    if not read(ctx, ctx['root']/'validation.json')['passed']:
        raise ValueError('behavioral validation required')
    cases = []
    for cid in ctx['config']['condition_ids']:
        for seed in ctx['config']['evaluation_seeds']:
            bundle, trace = case(ctx, cid, seed)
            cases.append(dict(condition_id=cid, evaluation_seed=seed, physical_hash=bundle.physical_hash(),
                              complete_trace_hash=trace_hash(trace)))
    write(ctx, ctx['root']/'cases.json', dict(cases=cases))
    rows = tasks(ctx['config'])
    with (ctx['root']/'tasks.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    prepared = {str(ctx['root']/n): file_hash(ctx['root']/n) for n in ['cases.json', 'tasks.csv', 'validation.json']}
    check(ctx)
    return write(ctx, p, dict(task_count=54, training_tasks=0, independent_confirmation=False,
        config=ctx['config'], prepared_files=prepared, sources=ctx['sources'], protected_files=ctx['protected'],
        parent_signature=ctx['parent']['signature'], baseline_parent_variant='R2'))


def evaluate_episode(ctx, agent, bundle, trace, variant):
    started = time.perf_counter(); warmup = 500
    if bundle.slots != 5500 or agent.input_dim != 77:
        raise ValueError('complete frozen D observation episode required')
    env = make_env(ctx['base'], trace, bundle, variant, warmup)
    obs, infos = env.reset(); agent.reset_episode(); agent.set_eval_mode(True)
    before = state_hash(agent); counters = ContentionMetrics(); carry = 0
    hashes = {k: hashlib.sha256() for k in ['actions', 'service', 'queue', 'reward', 'observations', 'masks']}
    executed_hash = hashlib.sha256()
    for t in range(bundle.slots):
        if t == warmup:
            # Arrivals at warmup have already been applied and are scored below.
            carry = sum(sum(p[1] < warmup for p in q) for q in env.queues)
            carry_bits = np.array([sum(p[0] for p in q if p[1] < warmup) for q in env.queues])
        backlog = np.array([bool(q) for q in env.queues])
        actions = agent.select_actions(obs, infos)
        nxt, reward, _, record = env.step(actions)
        for k, value in dict(actions=actions, service=record['served_bits'], queue=record['queue_lengths'],
            reward=reward, observations=obs, masks=np.stack([i['action_mask'] for i in infos])).items():
            hashes[k].update(np.ascontiguousarray(value).tobytes())
        executed_hash.update(np.ascontiguousarray(record['executed_actions']).tobytes())
        if t >= warmup:
            counters.add(env, obs, infos, actions, reward, record, backlog)
        obs, infos = nxt, env.agent_infos()
    r = counters.metrics(); carryout = sum(len(q) for q in env.queues)
    if r['generated_packets'] + carry != r['dropped_packets'] + r['completed_packets'] + carryout:
        raise AssertionError('packet ledger imbalance')
    end_bits = np.array([sum(p[0] for p in q) for q in env.queues])
    v = counters.vehicle
    residual = v['arrivals']*env.packet_size_bits + carry_bits - v['drops']*env.packet_size_bits - v['served_bits'] - end_bits
    np.testing.assert_allclose(residual, 0, rtol=0, atol=1e-4)
    if state_hash(agent) != before or agent.env_steps != 0 or len(agent.replay) or getattr(agent, 'update_count', 0):
        raise AssertionError('evaluation changed parameters or learned')
    r.update(carry_in_packets=carry, carry_out_packets=carryout,
        unfinished_scored_arrivals=r['generated_packets']-r['dropped_packets']-r['completed_scored_arrivals'],
        evaluation_parameters_frozen=True, frozen_parameter_hash=before, exploration_epsilon=0.,
        cqi_reference_mbps=ctx['base']['prepared']['references']['raw_link_q95'], dqi_reference_mbps=.7980265021324158,
        policy_input_cutoff='CQI=t-1; frozen DQI history200; previous P2 causal Markov theta',
        neural_training_tasks=0, compared_original_fields=[], wall_seconds=time.perf_counter()-started,
        packet_bit_ledger_max_abs_residual=float(np.abs(residual).max()),
        behavior_hashes={k: h.hexdigest() for k, h in hashes.items()}, executed_action_hash=executed_hash.hexdigest())
    return r


def run(ctx):
    frozen = freeze(ctx)
    agents = {p: load_policy(ctx['base'], p) for p in ctx['config']['policy_seeds']}
    done = 0; durations = []; current_key = None
    expected = {(r['condition_id'], r['evaluation_seed']): r for r in read(ctx, ctx['root']/'cases.json')['cases']}
    for task in tasks(ctx['config']):
        path = ctx['root']/'episodes'/f'{task["task_id"]}.json'
        if path.exists():
            row = read(ctx, path)
            if row['task'] != task or not row['evaluation_parameters_frozen']:
                raise ValueError('incompatible completed task')
            done += 1; continue
        key = (task['condition_id'], task['evaluation_seed'])
        if key != current_key:
            bundle, trace = case(ctx, *key); current_key = key
        progress(ctx, 'running', done, current=task['task_id'],
                 eta_seconds=float(np.mean(durations))*(54-done) if durations else None)
        result = evaluate_episode(ctx, agents[task['policy_seed']], bundle, trace, task['variant_id'])
        compared = []
        if task['variant_id'] == 'A_random':
            old = parent.read(ctx['parent'], ctx['parent']['root']/'episodes'/
                f'R2_{key[0]}_eval{key[1]}_policy{task["policy_seed"]}.json')
            compared = compare_original_metrics(result, old)
            if result['behavior_hashes'] != old['behavior_hashes'] or result['sample_distributions'] != old['sample_distributions']:
                raise AssertionError('A does not reproduce R2 full trajectory')
        if bundle.physical_hash() != expected[key]['physical_hash'] or trace_hash(trace) != expected[key]['complete_trace_hash']:
            raise AssertionError('shared physical or guidance array mutated')
        write(ctx, path, {**result, 'compared_original_fields': compared, 'task': task,
            'development_evidence': True, 'independent_confirmation': False,
            'coordination_overhead_ms': 0, 'theta_source': 'analytic_known_parameter_markov_P2',
            'runtime': runtime_metadata(ctx['base'])})
        done += 1; durations.append(result['wall_seconds'])
        message = f'{done}/54 {task["task_id"]} {result["wall_seconds"]:.2f}s'
        print(message, flush=True)
        with (ctx['root']/'run.log').open('a', encoding='utf-8') as f:
            f.write(message+'\n')
    original.verify_files(frozen['prepared_files']); check(ctx)
    report(ctx); result = verify(ctx); progress(ctx, 'completed', 54)
    return result


def episode_frame(ctx):
    rows = []; vehicle_rows = []
    for task in tasks(ctx['config']):
        r = read(ctx, ctx['root']/'episodes'/f'{task["task_id"]}.json')
        if r['task'] != task:
            raise ValueError('task mismatch')
        seconds = r['scored_slots']*.001
        r.update(underlay_goodput_mbps=r['underlay_served_bits']/seconds/1e6,
            overlay_goodput_mbps=r['overlay_served_bits']/seconds/1e6,
            low_power_ul_goodput_mbps=r['low_power_ul_served_bits']/seconds/1e6,
            contention_loss_fraction=r['contention_lost_count']/r['attempted_count'] if r['attempted_count'] else None)
        rows.append({**task, **{k:r[k] for k in METRICS}, 'original_fields_matched':len(r['compared_original_fields']),
            'evaluation_parameters_frozen':r['evaluation_parameters_frozen'], 'zero_ul_active_exposure':r['ul_active_channel_slots']==0,
            'wall_seconds':r['wall_seconds'], 'bit_residual':r['packet_bit_ledger_max_abs_residual']})
        for v in range(10):
            vehicle_rows.append({**task, 'vehicle':v, 'goodput_mbps':r['per_vehicle_goodput_mbps'][v],
                'plr':r['per_vehicle_plr'][v], **{k:values[v] for k,values in r['per_vehicle_counters'].items()}})
    return pd.DataFrame(rows), pd.DataFrame(vehicle_rows)


def report(ctx):
    df, vehicles = episode_frame(ctx); folder = ctx['root']/'tables'; folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder/'episode_metrics.csv', index=False); vehicles.to_csv(folder/'vehicle_metrics.csv', index=False)
    summary = df.groupby(['condition_id','variant_id'])[METRICS].agg(lambda x:x.mean(skipna=False)).reset_index()
    summary.to_csv(folder/'condition_summary.csv', index=False)
    df.groupby(['condition_id','variant_id','policy_seed'])[METRICS].agg(lambda x:x.mean(skipna=False)).to_csv(folder/'policy_seed_summary.csv')
    paired = []
    for cid in ctx['config']['condition_ids']:
        for a,b in [('B_queue_service','A_random'),('C_reassign','B_queue_service'),('C_reassign','A_random')]:
            x=df[(df.condition_id==cid)&(df.variant_id==a)].set_index(['policy_seed','evaluation_seed'])
            y=df[(df.condition_id==cid)&(df.variant_id==b)].set_index(['policy_seed','evaluation_seed'])
            for metric in METRICS:
                d=x[metric]-y[metric]
                paired.append(dict(condition_id=cid,treatment=a,control=b,metric=metric,paired_mean_delta=d.mean(skipna=False),
                    min_case_delta=d.min(skipna=False),max_case_delta=d.max(skipna=False),
                    positive_cases=int((d>1e-10).sum()),negative_cases=int((d < -1e-10).sum()),
                    zero_cases=int((d.abs()<=1e-10).sum()),valid_cases=int(d.notna().sum()),paired_cases=len(d)))
    pd.DataFrame(paired).to_csv(folder/'paired_changes.csv',index=False)
    lines=['# 多车争用开发诊断','',
        '54个episode；冻结D seeds1/3/5 × 开发trace860101/860113/860125 × reference/joint × 三种仲裁。',
        '固定R2：κ4、UL floor.2、OL θ>.5、因果解析P2；新增训练0。A复现上轮R2。', '',
        '| 情境 | 仲裁 | Goodput Mbps | PLR | PU访问违规 | PU活跃超限 | UL条件超限 | 竞争失败 | 接入数/slot | Jain公平性 |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for _,r in summary.iterrows():
        risk='NA' if pd.isna(r.underlay_active_interference_rate) else f'{r.underlay_active_interference_rate*100:.2f}%'
        lines.append(f'| {r.condition_id} | {r.variant_id} | {r.goodput_mbps:.2f} | {r.plr*100:.2f}% | '
            f'{r.pu_access_rate*100:.2f}% | {r.pu_active_interference_rate*100:.2f}% | {risk} | '
            f'{r.contention_loss_fraction*100:.2f}% | {r.grants_per_slot:.3f} | {r.jain_goodput_fairness:.4f} |')
    lines += ['', 'B：queue_packets × min(预计服务bits,队列剩余bits)选同信道赢家。',
        'C：保留B全部赢家，只给B失败请求分配空闲可行信道，保持原OL/UL模式；按同评分贪心匹配。',
        '预计服务使用原策略可见的t−1裁剪CQI、已知功率cap、固定带宽及θ。UL估计未计未知的当前PU→VT干扰，存在乐观偏差。',
        '真值只用于执行/评分；A/B/C共享同一物理与描述符数组。额外报告队列状态用于协调，假设协调零耗时，是理想协调诊断。',
        'C不救济自主停发车辆；失败数按最终授权计算，previous_channel_load仍按原始请求。总指标必须同时检查服务和风险。',
        '宏平均3×3；配对方向见paired_changes，不将9个配对当作9个独立训练重复；NA不记0。',
        '本轮不是完整CSMA/CA、不是神经预测器修复，也不是独立确认；不覆盖全部19条件。',
        '原论文、策略与结果均未改。协调扩展不能混称原控制器；正式比较须给主要baseline相同资源。',
        '目标PLR约16.07%、访问违规≤1%；完整性通过不代表达到性能目标。']
    path=ctx['root']/'report.md'; path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return write(ctx,ctx['root']/'analysis_manifest.json',dict(passed=True,episodes=54,
        outputs={str(p):file_hash(p) for p in [path,*sorted(folder.glob('*.csv'))]},training_tasks=0,independent_confirmation=False))


def verify(ctx):
    frozen=read(ctx,ctx['root']/'pilot_protocol_frozen.json'); original.verify_files(frozen['prepared_files'])
    analysis=read(ctx,ctx['root']/'analysis_manifest.json'); original.verify_files(analysis['outputs'])
    df,_=episode_frame(ctx)
    if len(df)!=54 or df.task_id.nunique()!=54 or not df.evaluation_parameters_frozen.all() or df.bit_residual.max()>1e-4:
        raise AssertionError('incomplete frozen pilot or ledger failure')
    if not (df[df.variant_id=='A_random'].original_fields_matched>=82).all():
        raise AssertionError('baseline replay missing')
    expected=df.groupby(['condition_id','variant_id'])[METRICS].agg(lambda x:x.mean(skipna=False))
    observed=pd.read_csv(ctx['root']/'tables/condition_summary.csv').set_index(['condition_id','variant_id'])
    np.testing.assert_allclose(observed.loc[expected.index,METRICS],expected,rtol=1e-10,atol=1e-10,equal_nan=True)
    check(ctx)
    return write(ctx,ctx['root']/'verification.json',dict(passed=True,episodes=54,baseline_replayed_episodes=18,
        training_tasks=0,protected_files_unchanged=len(ctx['protected']),independent_confirmation=False,
        numerical_integrity_is_not_performance_success=True))
