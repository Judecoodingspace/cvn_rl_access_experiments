"""Development-only reporting, preserving raw denominators and incomplete rows."""
import csv
from pathlib import Path
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ..r5c1_framework_v1.protocol import ROOT, read, sha
from ..r5c1_framework_v1.metrics import pool

ROWS = ['A1', 'A2', 'B1', 'B2']
METRICS = [('goodput_mbps_per_VT', 'Goodput per VT (Mbps)'), ('overflow_PLR', 'Overflow PLR'),
           ('PU_active_risk', 'PU-active risk')]
LABELS = {'A1': 'Induced Q', 'A2': 'Proposed DDQN', 'B1': 'HAR-MCP-MDDPG', 'B2': 'Proposed DDQN'}
COLORS = {'A1': '#a45b2a', 'A2': '#2166ac', 'B1': '#a45b2a', 'B2': '#2166ac'}


def write(path, data):
    from .runner import write as atomic_write
    return atomic_write(path, data)


def divide(a, b):
    return float(a / b) if b else None


def validate_score(score):
    c = score['counts']
    independently_calculated = {
        'goodput_mbps_per_VT': divide(score['served_bits'], 10 * score['slots'] * .001 * 1e6),
        'overflow_PLR': divide(c['dropped'], c['generated']),
        'PU_active_risk': divide(c['pu_violation'], c['pu_busy']),
        'UL_clip_per_positive_proposal': divide(c['clips'], c['positive_proposals'])}
    for name, expected in independently_calculated.items():
        actual = score[name]
        if (expected is None) != (actual is None) or (expected is not None and abs(expected-actual) > 1e-12):
            raise AssertionError(f'raw metric mismatch: {name}')
    start, end = score['queue_start'], score['queue_end']
    if start['packets'] + c['generated'] - c['dropped'] - c['completed'] != end['packets']:
        raise AssertionError('independent packet balance failed')
    residual = start['bits'] + 32000*(c['generated']-c['dropped']) - score['served_bits'] - end['bits']
    if abs(residual) > 1e-6 + 1e-10 * max(1, start['bits']+32000*c['generated']):
        raise AssertionError('independent bit balance failed')


def csv_write(path, records):
    if not records:
        return
    columns = list(dict.fromkeys(k for record in records for k in record))
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader(); writer.writerows(records)


def records(root):
    result = []
    for row in ROWS:
        for kind in ['validation', 'development_endpoint']:
            for path in sorted((root / 'tasks' / row / kind).glob('s*/*.json')):
                data = read(path); validate_score(data['score'])
                if data['row'] != row or data['kind'] != kind:
                    raise ValueError('evaluation path/data identity mismatch')
                result.append(data)
    return result


def finish(fig, folder, name, title):
    fig.suptitle(title, fontsize=11)
    fig.savefig(folder / f'{name}.png', dpi=150)
    fig.savefig(folder / f'{name}.svg')
    plt.close(fig)


def render(root, spec):
    begin = time.perf_counter(); folder = root / 'reports'; folder.mkdir(parents=True, exist_ok=True)
    data = records(root)
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    snapshots = {row: read(root / 'tasks' / row / 'training_snapshot.json') for row in ROWS
                 if (root / 'tasks' / row / 'training_snapshot.json').exists()}
    values = []; raw = []
    for r in data:
        s = r['score']
        values.append({'row': r['row'], 'kind': r['kind'], 'checkpoint': r['checkpoint'], 'seed': r['seed'],
                       'scoring_slots': s['slots'], **{k: s[k] for k, _ in METRICS},
                       'UL_clip_per_positive_proposal': s['UL_clip_per_positive_proposal']})
        raw.append({'row': r['row'], 'kind': r['kind'], 'checkpoint': r['checkpoint'], 'seed': r['seed'],
                    'scoring_slots': s['slots'], 'served_bits': s['served_bits'], **s['counts'],
                    'queue_start_packets': s['queue_start']['packets'], 'queue_end_packets': s['queue_end']['packets'],
                    'queue_start_bits': s['queue_start']['bits'], 'queue_end_bits': s['queue_end']['bits'],
                    'proposal_mw_sum': s['proposal_mw_sum'], 'executed_mw_sum': s['executed_mw_sum'],
                    'legal_channel_total': s['legal_channel_total'], 'physical_hash': r['physical_hash']})
    csv_write(folder / 'summary.csv', values); csv_write(folder / 'raw_counts.csv', raw)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout='constrained')
    for i, panel in enumerate([['A1', 'A2'], ['B1', 'B2']]):
        for j, (metric, label) in enumerate(METRICS):
            ax = axes[i, j]
            for row in panel:
                points = {r['checkpoint']: r['score'][metric] for r in data if r['kind'] == 'validation' and r['row'] == row}
                x = spec['validation']['checkpoints']
                y = [points.get(s, np.nan) for s in x]
                ax.plot(x, y, 'o-', color=COLORS[row], label=f'{row} {LABELS[row]}')
            ax.set_title('OL' if i == 0 else 'UL'); ax.set_ylabel(label); ax.set_xlabel('Controlled training slots')
            ax.set_xlim(-500, 20500); ax.set_xticks([0, 5000, 10000, 20000], ['0', '5k', '10k', '20k'])
            ax.grid(alpha=.2)
            if j == 0:
                ax.legend(fontsize=8)
    finish(fig, folder, 'validation_curves', 'MVE DEVELOPMENT: one trained seed per method; fixed validation trajectory\nMissing checkpoints remain blank; 5k B1 point is post-HAR / pre-DDPG')
    endpoints = [r for r in data if r['kind'] == 'development_endpoint']
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout='constrained')
    for i, panel in enumerate([['A1', 'A2'], ['B1', 'B2']]):
        for j, (metric, label) in enumerate(METRICS):
            ax = axes[i, j]
            for k, row in enumerate(panel):
                subset = [r for r in endpoints if r['row'] == row]
                if len(subset) == 3:
                    combined = pool([r['score'] for r in subset])[metric]
                    ax.bar(k, combined, width=.5, alpha=.25, color=COLORS[row])
                for n, seed in enumerate(spec['seeds']['development_endpoint']):
                    point = next((r for r in subset if r['seed'] == seed), None)
                    if point is not None:
                        ax.scatter(k + (n-1)*.09, point['score'][metric], marker=['o', 's', '^'][n], color=COLORS[row], s=35)
                if len(subset) < 3:
                    ax.text(k, .03, f'pending {len(subset)}/3', transform=ax.get_xaxis_transform(), ha='center', fontsize=8)
            ax.set_xticks([0, 1], panel); ax.set_xlim(-.5, 1.5); ax.set_ylabel(label)
            ax.set_title('OL' if i == 0 else 'UL'); ax.set_ylim(bottom=0); ax.grid(axis='y', alpha=.2)
    finish(fig, folder, 'paired_endpoint', 'MVE DEVELOPMENT: fixed 20k endpoint; 3 paired trajectories / one trained model\nDots = individual trajectories; translucent bars = pooled ratios; no training-seed error bars')
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout='constrained')
    for row in ['B1', 'B2']:
        windows = snapshots.get(row, {}).get('training_windows', [])
        x = [w['controlled'] for w in windows]
        for key, style, label in [('proposal_mw_sum', '--', 'proposed'), ('executed_mw_sum', '-', 'executed')]:
            axes[0, 0].plot(x, [divide(w[key], w['counts']['positive_proposals']) for w in windows], style,
                            color=COLORS[row], label=f'{row} {label}')
        axes[0, 1].plot(x, [w['UL_clip_per_positive_proposal'] for w in windows], color=COLORS[row], label=row)
        axes[0, 2].plot(x, [w['legal_channel_total'] / (w['slots']*10) for w in windows], color=COLORS[row], label=row)
    axes[0, 0].set_ylabel('Mean mW / positive proposal'); axes[0, 1].set_ylabel('UL clips / positive proposals')
    axes[0, 2].set_ylabel('Mean legal channels / VT turn')
    for row, state in snapshots.items():
        windows = state['training_windows']; x = [w['controlled'] for w in windows]
        axes[1, 0].plot(x, [w['reward_per_VT_slot'] for w in windows], label=row)
        if row in ['A2', 'B2']:
            axes[1, 1].plot(x, [w['learners'][0]['updates'] for w in windows], label=f'{row} DDQN')
        if row == 'A1':
            axes[1, 1].plot(x, [w['learners'][0]['online_updates'] for w in windows], label='A1 predictor / VT')
        if row == 'B1':
            axes[1, 1].plot(x, [w['learners'][0]['DDPG_updates'] for w in windows], label='B1 DDPG / VT')
            axes[1, 1].plot(x, [w['learners'][0]['HAR_updates'] for w in windows], '--', label='B1 HAR / VT')
            for key in ['critic', 'actor']:
                axes[1, 2].plot(x, [w['learners'][0]['losses'].get(key, np.nan) for w in windows], label=f'B1 VT0 {key}')
    axes[1, 0].set_ylabel('Training reward / VT slot'); axes[1, 1].set_ylabel('Genuine gradient updates')
    axes[1, 2].set_ylabel('B1 VT0 loss (diagnostic)')
    for ax in axes.flat:
        ax.set_xlabel('Controlled training slots'); ax.grid(alpha=.2)
        if ax.lines:
            ax.legend(fontsize=7)
    finish(fig, folder, 'diagnostics', 'MVE DEVELOPMENT: 500-controlled-slot training windows\nPower, clipping, legal sets and update clocks; training windows are not held-out evaluations')
    categories = ['Prediction', 'Selection', 'Gradient/HAR', 'PHY + MAC', 'Checkpoint', 'Evaluation']
    timing_rows = []
    for row in ROWS:
        state = snapshots.get(row, {}); c = state.get('costs', {})
        seconds = lambda key: c.get(key, {}).get('seconds', 0.)
        learner = seconds('learner'); online = seconds('induced_online')
        selection = seconds('selection_scheduling') - (learner if row.startswith('A') else 0) - online
        saves = [read(p)['seconds'] for p in (root / 'tasks' / row / 'checkpoint_receipts').glob('*.json')]
        timing_rows.append([seconds('measurement_prediction'), max(0, selection), learner+online+seconds('HAR_block'),
                            seconds('physical_execution'), sum(saves), sum(r['wall_seconds'] for r in data if r['row'] == row)])
    fig, ax = plt.subplots(figsize=(10, 4.5), layout='constrained')
    left = np.zeros(4)
    for j, name in enumerate(categories):
        durations = np.array([r[j]/60 for r in timing_rows])
        ax.barh(ROWS, durations, left=left, label=name); left += durations
    ax.set_xlabel('Measured component minutes (current committed records)'); ax.legend(fontsize=8, ncol=3)
    ax.grid(axis='x', alpha=.2)
    finish(fig, folder, 'runtime_breakdown', 'MVE DEVELOPMENT runtime components\nExcludes rendering, hashing/recovery overhead and some Python orchestration; not total elapsed time')
    csv_write(folder / 'runtime_components.csv', [dict(row=row, **dict(zip(categories, values))) for row, values in zip(ROWS, timing_rows)])
    pooled = []
    for row in ROWS:
        subset = [r['score'] for r in endpoints if r['row'] == row]
        if len(subset) == 3:
            value = pool(subset)
            pooled.append({'row': row, 'independent_training_models': 1, 'evaluation_trajectories': 3,
                           **{k: value[k] for k, _ in METRICS}})
    csv_write(folder / 'pooled_endpoint.csv', pooled)
    paired = []
    for a, b in [('A1', 'A2'), ('B1', 'B2')]:
        for seed in spec['seeds']['development_endpoint']:
            first = next((r for r in endpoints if r['row'] == a and r['seed'] == seed), None)
            second = next((r for r in endpoints if r['row'] == b and r['seed'] == seed), None)
            if first is not None and second is not None:
                if first['physical_hash'] != second['physical_hash']:
                    raise AssertionError('paired evaluation physical identity differs')
                paired.append({'panel': a[0], 'seed': seed, **{k: second['score'][k]-first['score'][k]
                              if second['score'][k] is not None and first['score'][k] is not None else None for k, _ in METRICS}})
    csv_write(folder / 'paired_differences.csv', paired)
    previous = read(folder / 'rendering.json') if (folder / 'rendering.json').exists() else {'calls': 0, 'seconds': 0.}
    write(folder / 'rendering.json', {'calls': previous['calls']+1, 'seconds': previous['seconds']+time.perf_counter()-begin})


def acceptance(root, spec):
    data = records(root)
    if len(data) != 28:
        raise AssertionError('expected 16 validation and 12 endpoint episodes')
    snapshots = {row: read(root / 'tasks' / row / 'training_snapshot.json') for row in ROWS}
    for row in ROWS:
        subset = [r for r in data if r['row'] == row]
        expected = {('validation', step, spec['seeds']['validation'][0]) for step in [0, 5000, 10000, 20000]}
        expected |= {('development_endpoint', 20000, seed) for seed in spec['seeds']['development_endpoint']}
        if {(r['kind'], r['checkpoint'], r['seed']) for r in subset} != expected:
            raise AssertionError('missing, duplicate or substituted evaluation')
        for r in subset:
            if r['score']['slots'] != (1000 if r['kind'] == 'validation' else 2500):
                raise AssertionError('scoring budget differs')
        if snapshots[row]['training_physical_slots'] != 20800:
            raise AssertionError('training physical budget differs')
    for point in {(r['kind'], r['checkpoint'], r['seed']) for r in data}:
        hashes = [r['physical_hash'] for r in data if (r['kind'], r['checkpoint'], r['seed']) == point]
        if len(hashes) != 4 or len(set(hashes)) != 1:
            raise AssertionError('unpaired physical episodes')
    for index, seed in enumerate(spec['seeds']['train']):
        hashes = [snapshots[row]['episodes'][index]['physical_hash'] for row in ROWS]
        if len(set(hashes)) != 1 or any(snapshots[row]['episodes'][index]['seed'] != seed for row in ROWS):
            raise AssertionError('unpaired training episodes')
    saves = {row: len(list((root / 'tasks' / row / 'checkpoint_receipts').glob('*.json'))) for row in ROWS}
    if saves != {'A1': 5, 'A2': 5, 'B1': 18, 'B2': 5}:
        raise AssertionError(f'unexpected full-save accounting: {saves}')
    physical = sum(x['training_physical_slots'] for x in snapshots.values()) + sum(500+r['score']['slots'] for r in data)
    if physical != spec['accounting']['total_logical_physical_slots']:
        raise AssertionError('total logical physical slots differ')
    from .runner import specification, source_identity, VERIFY_ROOT
    specification()
    verification = read(VERIFY_ROOT / 'verification.json')
    if not verification['passed'] or verification['sources'] != source_identity(spec):
        raise AssertionError('verification identity drift')
    return {'passed': True, 'stage': 'MVE_development', 'research_evidence': False,
            'completed_rows': ROWS, 'controlled_per_row': 20000, 'independent_training_seeds_per_row': 1,
            'total_logical_physical_slots': physical, 'evaluation_episodes': 28, 'full_saves': saves,
            'B1_HAR_updates_per_VT': [x['HAR_updates'] for x in snapshots['B1']['learners']],
            'B1_DDPG_updates_per_VT': [x['DDPG_updates'] for x in snapshots['B1']['learners']],
            'paired_physical_hashes_passed': True, 'raw_metric_reduction_passed': True,
            'verification_sha256': sha(VERIFY_ROOT / 'verification.json'),
            'formal_training_started': False, 'convergence_or_superiority_claim': False}
