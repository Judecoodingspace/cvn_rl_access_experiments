"""Lightweight process-aware monitor; it imports no training runtime."""
import json
import time
from pathlib import Path
from ..r5c1_framework_v3.monitor import pid_alive

ROOT = Path(__file__).resolve().parents[4]
RUN_ROOT = ROOT / 'results/revision_round2/r5c1_minimal_continuous_v3_to30k_20261022'
ROWS = ['A1', 'A2', 'B1', 'B2']


def status(root=RUN_ROOT):
    path = Path(root) / 'progress.json'
    if not path.exists():
        return {'phase': 'not_started', 'training_started': False,
                'row_controlled': {r: 20000 for r in ROWS}, 'target_per_row': 30000,
                'new_work_fraction': 0., 'output_root': str(root)}
    result = json.loads(path.read_text(encoding='utf-8'))
    result['pid_alive'] = pid_alive(result.get('pid'))
    result['progress_age_seconds'] = max(0., time.time()-path.stat().st_mtime)
    result['new_work_fraction'] = sum(max(0, n-20000) for n in result['row_controlled'].values())/40000
    if result['phase'] not in ['complete_30k_stop', 'error', 'interrupted_resume_same_command'] and not result['pid_alive']:
        result['process_state'] = 'not_running_resume_same_command'
    return result


def monitor(watch=False, interval=5, as_json=False):
    try:
        while True:
            result = status()
            if as_json:
                print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
            else:
                rows = ' | '.join(f'{r}: {n:,}/30,000' for r, n in result['row_controlled'].items())
                print(f"{time.strftime('%H:%M:%S')} {result['phase']} | added 10k work={result['new_work_fraction']:.1%} | {rows}", flush=True)
                if result.get('HAR_remaining'): print(f"  HAR updates remaining: {result['HAR_remaining']}", flush=True)
                if result.get('process_state'): print(f"  {result['process_state']}", flush=True)
            if not watch or result['phase'] == 'complete_30k_stop':
                return result
            time.sleep(max(1, interval))
    except KeyboardInterrupt:
        print('Monitor stopped; training is unaffected.', flush=True)
