"""Lightweight progress, importing no neural-network runtime."""
import json
from pathlib import Path
import time
from ..r5c1_framework_v3.monitor import pid_alive

RUN_ROOT=Path(__file__).resolve().parents[4]/'results/revision_round2/r5c1_proposed_only_v4_20k_20261022'


def status():
    p=RUN_ROOT/'progress.json'
    if not p.exists():return {'phase':'not_started','row_controlled':{'A2':0,'B2':0},'target_per_row':20000,'output_root':str(RUN_ROOT)}
    value=json.loads(p.read_text(encoding='utf-8'));value['pid_alive']=pid_alive(value.get('pid'))
    value['progress_age_seconds']=max(0,time.time()-p.stat().st_mtime)
    if not value['pid_alive'] and value['phase'] not in ['complete_20k_stop','error','interrupted_resume_same_command']:
        value['process_state']='not_running_resume_same_command'
    return value


def monitor(watch=False,interval=5,as_json=False):
    try:
        while True:
            r=status()
            if as_json:print(json.dumps(r,ensure_ascii=False,indent=2),flush=True)
            else:
                counts=r['row_controlled'];total=sum(counts.values())/40000
                print(f"{time.strftime('%H:%M:%S')} {r['phase']} | total={total:.1%} | "+' | '.join(f'{k} {v:,}/20,000 ({v/20000:.1%})' for k,v in counts.items()),flush=True)
                if r.get('process_state'):print('  '+r['process_state'],flush=True)
            if not watch or r['phase']=='complete_20k_stop':return r
            time.sleep(max(1,interval))
    except KeyboardInterrupt:print('Monitor stopped; training is unaffected.',flush=True)
