"""Offline report copy: original statistical/plot bodies; Torch-free physical-array adapter.
Frozen training/evaluation sources remain untouched; provenance is recorded by the CLI.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from cvn_rl.experiments.r5c2_v2.protocol import file_hash, write_json
from cvn_rl.experiments.r5c2_training_diagnostics.protocol import signed_read, verify_dependencies, verify_files

METRICS = ['goodput_mbps', 'plr', 'pu_interference_rate', 'pu_access_rate', 'mean_reward',
           'mean_queue_packets_per_vt', 'voluntary_idle_rate', 'forced_idle_rate',
           'cqi_clip_fraction', 'dqi_mean', 'reward_clip_fraction']


def decomposition(matrix):
    matrix = np.asarray(matrix, float)
    mean = matrix.mean()
    row = matrix.mean(1)[:, None] - mean
    col = matrix.mean(0)[None, :] - mean
    residual = matrix - mean - row - col
    ss = dict(policy_seed=matrix.shape[1] * float((row ** 2).sum()),
              train_trace=matrix.shape[0] * float((col ** 2).sum()),
              interaction_or_residual=float((residual ** 2).sum()))
    total = sum(ss.values())
    return dict(mean=float(mean), sum_of_squares=ss,
                fractions={k: v / total if total else 0. for k, v in ss.items()},
                interpretation='finite 5x5 descriptive decomposition; one fit per cell, no unbiased population variance claim')


def interval(values, config, crossed=False):
    x = np.asarray(values, float)
    rng = np.random.default_rng(config['bootstrap_seed'])
    n = config['bootstrap_draws']
    if crossed:
        ri = rng.integers(0, x.shape[0], (n, x.shape[0]))
        ci = rng.integers(0, x.shape[1], (n, x.shape[1]))
        draws = x[ri[:, :, None], ci[:, None, :]].mean((1, 2))
    else:
        draws = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return [float(np.quantile(draws, .025)), float(np.quantile(draws, .975))]


def report(ctx):
    verify_dependencies(ctx, True)
    root = ctx['root']
    signature = ctx['prepared']['signature']
    episode_rows, train_rows, behavior_rows, update_rows = [], [], [], []
    inputs = {}
    for task in ctx['tasks']:
        train_path = root / 'training' / task['task_id'] / 'result.json'
        run = signed_read(train_path, signature)
        verify_files(run['artifacts'])
        eval_path = root / 'evaluation' / task['task_id'] / 'result.json'
        ev = signed_read(eval_path, signature)
        if ev['task'] != task or ev['episodes'] != 55:
            raise ValueError('complete 55-episode evaluation per task required')
        verify_files(ev['artifacts'])
        inputs[str(train_path)] = file_hash(train_path)
        inputs[str(eval_path)] = file_hash(eval_path)
        inputs.update(ev['artifacts'])
        for path in ev['artifacts']:
            row = signed_read(path, signature)
            episode_rows.append({**task, 'eval_trace_seed': row['eval_trace_seed'],
                                 'learning_step': row['learning_step'], 'pool': row['pool'],
                                 **{k: row[k] for k in METRICS}})
        train_rows.append({**task, 'training_seconds': run['training_seconds'],
                           'initial_parameter_hash': run['initial_parameter_hash'],
                           'final_parameter_hash': run['final_parameter_hash']})
        for filename, destination in [('behavior.csv', behavior_rows), ('updates.csv', update_rows)]:
            table = pd.read_csv(train_path.parent / filename)
            table['task_id'] = task['task_id']
            table['arm'] = task['arm']
            table['system'] = task['system']
            # Update logs are aggregated here; all raw per-update logs remain available.
            if filename == 'updates.csv':
                table['learning_block'] = ((table.learning_step - 1) // 1000 + 1) * 1000
                table = table.groupby(['task_id', 'arm', 'system', 'learning_block']).mean(numeric_only=True).reset_index()
            destination.append(table)
    episodes = pd.DataFrame(episode_rows)
    if len(episodes) != 4400:
        raise ValueError('all 4400 diagnosis episodes required')
    train_summary = pd.DataFrame(train_rows)
    if train_summary.groupby('policy_seed').initial_parameter_hash.nunique().max() != 1:
        raise AssertionError('fixed policy seed must preserve initialization across traces and arms')
    train_summary.to_csv(root / 'training_summary.csv', index=False)
    policy = episodes[episodes.pool == 'test_seen'].groupby(
        ['task_id', 'arm', 'system', 'policy_seed', 'train_pool_id'], dropna=False)[METRICS].mean().reset_index()
    policy['train_trace_seed'] = policy.task_id.map({t['task_id']: t['train_trace_seed'] for t in ctx['tasks']})
    curves = episodes[episodes.pool == 'validation'].groupby(
        ['task_id', 'arm', 'system', 'policy_seed', 'train_pool_id', 'learning_step'], dropna=False)[METRICS].mean().reset_index()
    base = policy[policy.arm == 'A']
    paired = base.pivot(index=['policy_seed', 'train_trace_seed'], columns='system', values='goodput_mbps').reset_index()
    paired['gain_mbps'] = paired.C00 - paired.B00
    attribution = {}
    matrices = {}
    for name, col in [('C00', 'C00'), ('B00', 'B00'), ('paired_gain', 'gain_mbps')]:
        mat = paired.pivot(index='policy_seed', columns='train_trace_seed', values=col).reindex(index=range(1, 6), columns=range(1, 6))
        matrices[name] = mat
        attribution[name] = decomposition(mat.to_numpy())
        attribution[name]['ci95_fixed_evaluation_pool'] = interval(mat.to_numpy(), ctx['config'], True)
        mat.to_csv(root / f'matrix_{name}.csv')
    arms = policy[(policy.arm != 'A') | (policy.train_trace_seed == 1)]
    arm_paired = arms.pivot(index=['arm', 'policy_seed'], columns='system', values='goodput_mbps').reset_index()
    arm_paired['gain_mbps'] = arm_paired.C00 - arm_paired.B00
    contrasts = []
    for name, coefficients in [('B_minus_A', {'B': 1, 'A': -1}),
                                ('C_minus_A', {'C': 1, 'A': -1}),
                                ('D_minus_A', {'D': 1, 'A': -1}),
                                ('scaling_main_effect', {'B': .5, 'D': .5, 'A': -.5, 'C': -.5}),
                                ('organization_main_effect', {'C': .5, 'D': .5, 'A': -.5, 'B': -.5}),
                                ('interaction_D_minus_C_minus_B_plus_A', {'D': 1, 'C': -1, 'B': -1, 'A': 1})]:
        for system in ('C00', 'B00', 'paired_gain'):
            column = 'gain_mbps' if system == 'paired_gain' else system
            pivot = arm_paired.pivot(index='policy_seed', columns='arm', values=column)
            delta = sum(pivot[arm].to_numpy() * coef for arm, coef in coefficients.items())
            ci = interval(delta, ctx['config'])
            contrasts.append(dict(contrast=name, system=system, mean_mbps=float(delta.mean()),
                                  low95=ci[0], high95=ci[1], paired_seed_std=float(delta.std(ddof=1)),
                                  resampling_unit='five paired policy seeds; fixed training pools and evaluation pool'))
    arms_summary = arms.groupby(['arm', 'system'])[METRICS].agg(['mean', 'std'])
    btable = pd.concat(behavior_rows, ignore_index=True)
    utable = pd.concat(update_rows, ignore_index=True)
    for table in (btable, utable):
        for key in ('policy_seed', 'train_pool_id'):
            table[key] = table.task_id.map({t['task_id']: t[key] for t in ctx['tasks']})
    episodes.to_csv(root / 'episode_metrics.csv', index=False)
    policy.to_csv(root / 'policy_metrics.csv', index=False)
    curves.to_csv(root / 'validation_curves.csv', index=False)
    paired.to_csv(root / 'base_paired_gains.csv', index=False)
    arm_paired.to_csv(root / 'arm_paired_gains.csv', index=False)
    pd.DataFrame(contrasts).to_csv(root / 'factor_contrasts.csv', index=False)
    arms_summary.to_csv(root / 'arm_summary.csv')
    btable.to_csv(root / 'training_behavior.csv', index=False)
    utable.to_csv(root / 'learning_diagnostics.csv', index=False)
    # Raw exogenous distribution diagnostics: no policy-dependent queues mixed into this table.
    distribution = []
    from cvn_rl.reporting.r5c2_offline_data import load_trace
    for item in ctx['prepared']['traces']:
        b, _ = load_trace(item)
        segments = [('all', 0, b.slots)]
        if item['kind'] == 'train_continuous':
            segments += [('first5s', 0, 5000), ('last10s', 20000, 30000)]
        elif item['kind'] in ('validation', 'test_seen'):
            segments += [('scored', 500, 5500)]
        for segment, start, end in segments:
            a = b.arrays
            rates = a['rate_mbps'][start:end]
            distance = np.linalg.norm(a['position_m'][start:end] - np.array(ctx['formal']['entry']['physics']['bs_position_m']), axis=-1)
            for scale, ref in ctx['prepared']['references'].items():
                distribution.append(dict(trace_id=item['trace_id'], kind=item['kind'], segment=segment,
                                         reference_kind=scale, reference_mbps=ref, mean_bs_distance_m=float(distance.mean()),
                                         median_rate_mbps=float(np.median(rates)), clip_fraction=float((rates >= ref).mean()),
                                         underlay_feasible_fraction=float((a['power_cap'][start:end] > .2).mean())))
    pd.DataFrame(distribution).to_csv(root / 'input_distribution.csv', index=False)
    plot(root, matrices, arms, curves, btable, utable, pd.DataFrame(distribution))
    summary = dict(signature=signature, training_tasks=80, evaluation_episodes=4400,
                   descriptive_attribution=attribution, factor_contrasts=contrasts,
                   convergence_proven=False, successful_diagnosis_does_not_require_positive_ci=True,
                   old_formal_protocol_unchanged=True, test_pool_seen=True,
                   limitations=['DQI model trained once and held fixed', 'five levels per training axis',
                                'fixed X1 or fixed SHORT6 in factor contrast; not general robustness proof',
                                'episode organization includes reset and history-availability effects',
                                'exploratory multiple contrasts; intervals are not multiplicity adjusted'],
                   created=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    write_json(root / 'summary.json', summary)
    lines = ['# R5-C2：训练波动诊断结果', '',
             '本报告比较完整的预先指定矩阵与四组条件，不按结果挑选种子或 checkpoint。', '',
             '## 1. 训练随机性与训练 trace', '',
             '| 指标 | 均值 Mbps | 策略种子成分 | 训练 trace 成分 | 交互/剩余成分 |',
             '|---|---:|---:|---:|---:|']
    for name, result in attribution.items():
        f = result['fractions']
        lines.append(f'| {name} | {result["mean"]:.3f} | {f["policy_seed"]:.1%} | {f["train_trace"]:.1%} | {f["interaction_or_residual"]:.1%} |')
    lines += ['', '这是有限矩阵的描述性平方和分解，不能直接解释为总体因果贡献或无偏方差估计。', '',
              '## 2. CQI 缩放与训练组织', '',
              '见 factor_contrasts.csv、arm_summary.csv 与 figures/factor_contrasts.pdf。',
              '同时查看 goodput、PLR、PU 违规、reward 和主动不接入；吞吐收益不能替代安全性判断。', '',
              '## 3. 学习行为与尚未解决的问题', '',
              '固定验证场景的 5k–30k 曲线用于观察学习过程；reward 上升不能单独证明收敛。',
              'CQI 缩放影响仅由受控对比支持，不能从输入截断比例直接推断其造成波动。',
              '训练 trace 分解、短 episode 对比也不自动证明某个物理机制是唯一原因。', '',
              '## 4. 后续决策', '',
              '本轮不自动采用新配置，也不自动重训全部敏感性条件。若采用新协议，需另行固定协议并使用未参与设置选择的新确认数据。', '',
              '原正式图表与冻结结果保持独立；本轮为训练诊断证据。']
    (root / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    verify_dependencies(ctx, True)
    signed_read(ctx['root'] / 'preflight.json', signature)
    write_json(root / 'verification.json', dict(passed=True, signature=signature, input_hashes=inputs,
               training_tasks=80, evaluation_episodes=4400, no_performance_selection=True,
               source_hashes=ctx['sources']))
    return summary


def plot(root, matrices, arms, curves, behavior, updates, distribution):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder = root / 'figures'
    folder.mkdir(exist_ok=True)

    def save(fig, name):
        for ext in ('pdf', 'png', 'svg'):
            fig.savefig(folder / f'{name}.{ext}', dpi=220)
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    for ax, (name, mat) in zip(axes, matrices.items()):
        vmax = max(float(np.abs(mat.to_numpy()).max()), 1.)
        im = ax.imshow(mat, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, f'{mat.iloc[i,j]:.1f}', ha='center', va='center', fontsize=8)
        ax.set(xticks=range(5), xticklabels=range(1, 6), yticks=range(5), yticklabels=range(1, 6),
               xlabel='Training trace seed', ylabel='Policy seed', title=name)
        fig.colorbar(im, ax=ax, label='Mbps')
    save(fig, 'seed_trace_matrices')
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for ax, metric in zip(axes, ('goodput_mbps', 'plr', 'pu_interference_rate')):
        for system, offset in [('C00', -.1), ('B00', .1)]:
            for index, arm in enumerate('ABCD'):
                vals = arms[(arms.system == system) & (arms.arm == arm)][metric].to_numpy()
                ax.scatter(np.full(len(vals), index + offset), vals, s=20, alpha=.65)
                ax.plot(index + offset, vals.mean(), 's', color='black', markersize=5)
        ax.set(xticks=range(4), xticklabels=list('ABCD'), ylabel=metric,
               title='C00 left / B00 right; dots = seeds')
    save(fig, 'factor_contrasts')
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for ax, metric in zip(axes, ('goodput_mbps', 'plr', 'pu_interference_rate')):
        for (arm, system), table in curves.groupby(['arm', 'system']):
            table = table[(table.train_pool_id == 'X1') | (table.arm != 'A')]
            mean = table.groupby('learning_step')[metric].mean()
            ax.plot(mean.index, mean.values, label=f'{arm}/{system}')
        ax.set(xlabel='Learning slots', ylabel=metric)
        ax.grid(alpha=.2)
    axes[-1].legend(fontsize=7)
    save(fig, 'validation_learning_curves')
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    for ax, (table, x, metric) in zip(axes, [(behavior, 'learning_step', 'voluntary_idle_rate'),
                                           (updates, 'learning_block', 'td_loss'),
                                           (updates, 'learning_block', 'gradient_clipped')]):
        subset = table[(table.arm != 'A') | (table.train_pool_id == 'X1')]
        for (arm, system), group in subset.groupby(['arm', 'system']):
            mean = group.groupby(x)[metric].mean()
            ax.plot(mean.index, mean.values, label=f'{arm}/{system}')
        ax.set(xlabel='Learning slots', ylabel=metric)
        ax.legend(fontsize=6)
    save(fig, 'behavior_and_updates')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    group = distribution.groupby(['kind', 'reference_kind']).clip_fraction.mean().unstack()
    group.plot.bar(ax=axes[0])
    axes[0].set_ylabel('CQI clipping fraction')
    distribution[distribution.reference_kind == 'original_t00'].groupby('kind').mean_bs_distance_m.mean().plot.bar(ax=axes[1])
    axes[1].set_ylabel('Mean BS distance (m)')
    save(fig, 'input_distribution')
