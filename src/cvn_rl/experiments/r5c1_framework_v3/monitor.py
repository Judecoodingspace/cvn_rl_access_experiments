"""Read-only progress monitor, without importing the training runtime."""
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[4]
RUN_ROOT = ROOT / 'results/revision_round2/r5c1_minimal_continuous_v3_20261022'


def pid_alive(pid):
    if not pid: return False
    if os.name != 'nt':
        try: os.kill(pid, 0); return True
        except OSError: return False
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = kernel.OpenProcess(0x1000, False, int(pid))
    if not handle: return False
    try:
        code = wintypes.DWORD()
        return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
    finally: kernel.CloseHandle(handle)


def status():
    p = RUN_ROOT / 'progress.json'
    if not p.exists():
        return {'phase': 'not_started', 'training_started': False, 'target_per_row': 20000,
                'row_controlled': {r: 0 for r in ['A1', 'A2', 'B1', 'B2']}, 'output_root': str(RUN_ROOT)}
    result = json.loads(p.read_text(encoding='utf-8'))
    result['pid_alive'] = pid_alive(result.get('pid'))
    result['progress_age_seconds'] = max(0., time.time()-p.stat().st_mtime)
    if result['phase'] not in ['complete_20k_stop', 'error', 'interrupted_resume_same_command'] and not result['pid_alive']:
        result['process_state'] = 'not_running_resume_same_command'
    return result


def display(result):
    counts = result['row_controlled']
    parts = ' | '.join(f'{r}: {n:,}/20,000 ({n/20000:.1%})' for r, n in counts.items())
    total = sum(counts.values())/80000
    print(f"{time.strftime('%H:%M:%S')} {result['phase']} | total={total:.1%} | {parts}", flush=True)
    if result.get('HAR_remaining'): print(f"  HAR individual updates remaining: {result['HAR_remaining']}", flush=True)
    if result.get('process_state'): print(f"  {result['process_state']}", flush=True)


def monitor(watch=False, interval=5, as_json=False):
    try:
        while True:
            result = status()
            print(json.dumps(result, ensure_ascii=False, indent=2), flush=True) if as_json else display(result)
            if not watch or result['phase'] == 'complete_20k_stop': return result
            time.sleep(max(1, interval))
    except KeyboardInterrupt:
        print('Monitor stopped; training process is unaffected.', flush=True)
