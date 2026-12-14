"""Same six-panel style, raw denominators and honest partial learning curves."""
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ..r5c1_framework_v1.protocol import read
from ..r5c1_framework_mve_v1.reporting import validate_score

METRICS = [('goodput_mbps_per_VT', 'Goodput per VT (Mbps)'),
           ('overflow_PLR', 'Overflow PLR'), ('PU_active_risk', 'PU-active risk')]
LABELS = {'A1': 'Induced Q', 'A2': 'Proposed v3 DDQN', 'B1': 'HAR-MCP-MDDPG', 'B2': 'Proposed v3 DDQN'}


def csv_write(path, rows):
    if not rows: return
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def render(root, technical=False):
    root = Path(root); out = root / 'reports'; out.mkdir(parents=True, exist_ok=True)
    records = []
    for path in (root / 'tasks').glob('*/validation/s*/*.json'):
        r = read(path); validate_score(r['score']); records.append(r)
    summary = []; counts = []
    for r in sorted(records, key=lambda r: (r['row'], r['checkpoint'], r['seed'])):
        s = r['score']
        common = {'row': r['row'], 'controlled': r['checkpoint'], 'seed': r['seed'], 'score_slots': s['slots']}
        summary.append(dict(common, **{k: s[k] for k, _ in METRICS}))
        counts.append(dict(common, served_bits=s['served_bits'], **s['counts'],
                           queue_start_packets=s['queue_start']['packets'], queue_end_packets=s['queue_end']['packets'],
                           queue_start_bits=s['queue_start']['bits'], queue_end_bits=s['queue_end']['bits'],
                           physical_hash=r['physical_hash'], control_cap_hash=r['control_cap_hash']))
    csv_write(out / 'validation_summary.csv', summary); csv_write(out / 'raw_counts.csv', counts)
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout='constrained')
    for i, rows in enumerate([['A1', 'A2'], ['B1', 'B2']]):
        for j, (metric, label) in enumerate(METRICS):
            ax = axes[i, j]
            for row, color in zip(rows, ['#a45b2a', '#2166ac']):
                points = sorted([r for r in records if r['row'] == row], key=lambda r: r['checkpoint'])
                if points:
                    ax.plot([r['checkpoint'] for r in points], [r['score'][metric] for r in points],
                            'o-', color=color, label=f'{row} {LABELS[row]}')
            ax.set_title('OL' if i == 0 else 'UL'); ax.set_ylabel(label)
            ax.set_xlabel('Controlled training slots (5k = 1 episode)')
            ax.set_xlim(-500, 20500); ax.set_xticks([0, 5000, 10000, 15000, 20000], ['0', '5k', '10k', '15k', '20k'])
            ax.grid(alpha=.2)
            if j == 0 and ax.lines: ax.legend(fontsize=8)
    fig.suptitle(('TECHNICAL PREFLIGHT: actual checks, not preview learning evidence' if technical else
                  'V3 20k PREVIEW: one trained seed per row; fixed validation trajectory')+
                 '\nMissing checkpoints remain blank; B1 first 5k is random data collection + HAR', fontsize=11)
    for suffix in ['png', 'svg']: fig.savefig(out / f'validation_curves.{suffix}', dpi=150)
    plt.close(fig)
    snapshots = {r: read(root / 'tasks' / r / 'training_snapshot.json') for r in LABELS
                 if (root / 'tasks' / r / 'training_snapshot.json').exists()}
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout='constrained')
    for i, rows in enumerate([['A1', 'A2'], ['B1', 'B2']]):
        for j, (name, label) in enumerate([('attempt_fraction', 'Attempts / VT-slot'),
                                           ('contention_fraction', 'Contention losses / attempts'),
                                           ('reward', 'Physical reward / VT-slot')]):
            ax = axes[i, j]
            for row, color in zip(rows, ['#a45b2a', '#2166ac']):
                windows = snapshots.get(row, {}).get('training_windows', [])
                def value(w):
                    c = w['counts']
                    if name == 'attempt_fraction': return c['attempts']/(10*w['slots'])
                    if name == 'contention_fraction': return c['contention_lost']/max(1, c['attempts'])
                    return w['reward_per_VT_slot']
                if windows: ax.plot([w['controlled'] for w in windows], [value(w) for w in windows], color=color, label=row)
            ax.set_title('OL' if i == 0 else 'UL'); ax.set_ylabel(label); ax.set_xlabel('Controlled training slots')
            ax.grid(alpha=.2)
            if j == 0 and ax.lines: ax.legend(fontsize=8)
    fig.suptitle('Actual training diagnostics; reward is not a convergence or superiority certificate', fontsize=11)
    for suffix in ['png', 'svg']: fig.savefig(out / f'diagnostics.{suffix}', dpi=150)
    plt.close(fig)
    return {'validation_records': len(records), 'summary': str(out / 'validation_summary.csv')}
