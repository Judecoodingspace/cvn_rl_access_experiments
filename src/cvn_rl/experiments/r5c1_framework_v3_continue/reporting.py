"""Original visual style with a cumulative 30k axis and preserved raw counts."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ..r5c1_framework_v1.protocol import read
from ..r5c1_framework_mve_v1.reporting import validate_score
from ..r5c1_framework_v3.reporting import LABELS, METRICS, csv_write


def learning_records(records, technical=False):
    selected = [r for r in records if r.get('kind') == 'validation' and r['seed'] == 66224001 and r['score']['slots'] == 2500]
    if not technical and len(selected) != len(records):
        raise ValueError('mixed technical/other-trajectory records cannot enter the learning curve')
    return selected


def render(root, technical=False):
    root = Path(root); out = root / 'reports'; out.mkdir(parents=True, exist_ok=True)
    records = [read(p) for p in (root / 'tasks').glob('*/validation/s*/*.json')]
    records.sort(key=lambda r: (r['row'], r['checkpoint'], r['seed']))
    learning = learning_records(records, technical)
    summary, counts = [], []
    for r in records:
        s = r['score']; validate_score(s)
        common = {'row': r['row'], 'controlled': r['checkpoint'], 'seed': r['seed'], 'score_slots': s['slots'], 'kind': r['kind']}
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
                points = [r for r in learning if r['row'] == row]
                if points: ax.plot([r['checkpoint'] for r in points], [r['score'][metric] for r in points],
                                   'o-', color=color, label=f'{row} {LABELS[row]}')
            ax.axvline(20000, color='#777777', linestyle=':', linewidth=1)
            ax.set_title('OL' if i == 0 else 'UL'); ax.set_ylabel(label)
            ax.set_xlabel('Cumulative controlled slots (5k = 1 episode)')
            ticks = list(range(0, 30001, 5000)); ax.set_xlim(-500, 30500)
            ax.set_xticks(ticks, ['0']+[f'{t//1000}k' for t in ticks[1:]])
            ax.grid(alpha=.2)
            if j == 0 and ax.lines: ax.legend(fontsize=8)
    fig.suptitle(('TECHNICAL CHECK: short recovery probes excluded from learning curves' if technical else 'V3 continuous 20k -> 30k diagnostic')+
                 '\nOriginal 0-20k observations retained; fixed validation trajectory; missing points remain blank', fontsize=11)
    for suffix in ['png', 'svg']: fig.savefig(out / f'validation_curves.{suffix}', dpi=150)
    plt.close(fig)
    snapshots = {r: read(root / 'tasks' / r / 'training_snapshot.json') for r in LABELS
                 if (root / 'tasks' / r / 'training_snapshot.json').exists()}
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout='constrained')
    for i, rows in enumerate([['A1', 'A2'], ['B1', 'B2']]):
        for j, name in enumerate(['attempt_fraction', 'contention_fraction', 'reward']):
            ax = axes[i, j]
            for row, color in zip(rows, ['#a45b2a', '#2166ac']):
                windows = snapshots.get(row, {}).get('training_windows', [])
                def value(w):
                    c = w['counts']
                    if name == 'attempt_fraction': return c['attempts']/(10*w['slots'])
                    if name == 'contention_fraction': return c['contention_lost']/max(1, c['attempts'])
                    return w['reward_per_VT_slot']
                if windows: ax.plot([w['controlled'] for w in windows], [value(w) for w in windows], color=color, label=row)
            ax.axvline(20000, color='#777777', linestyle=':', linewidth=1)
            ax.set_title('OL' if i == 0 else 'UL'); ax.set_xlabel('Cumulative controlled training slots')
            ax.set_xlim(0, 30000); ax.grid(alpha=.2)
            ax.set_ylabel(['Attempts / VT-slot', 'Contention losses / attempts', 'Physical reward / VT-slot'][j])
            if j == 0 and ax.lines: ax.legend(fontsize=8)
    fig.suptitle('Actual training diagnostics; dotted line marks the preserved 20k parent', fontsize=11)
    for suffix in ['png', 'svg']: fig.savefig(out / f'diagnostics.{suffix}', dpi=150)
    plt.close(fig)
    return {'validation_records': len(records), 'learning_curve_records': len(learning), 'summary': str(out / 'validation_summary.csv')}
