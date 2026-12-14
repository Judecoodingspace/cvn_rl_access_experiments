"""One stage-cost table, separate empirical timing and modeled delivery panels."""
import csv
from collections import defaultdict
from pathlib import Path
import shutil
import subprocess
import numpy as np
from . import protocol
from . import cost_runtime as runtime


def records(path):
    with path.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))


def stats(values):
    a=np.asarray(values)
    return dict(samples=len(a),p50=float(np.quantile(a,.5)) if len(a) else None,
        p95=float(np.quantile(a,.95)) if len(a) else None,mean=float(np.mean(a)) if len(a) else None)


def signaling(folder,summary,plan,slots):
    """Whole-episode UL/DL rates, including serialized fraction at horizon.

    queued_bits in the original engine excludes the active message. Outstanding
    TX bits here include its remainder; in-flight propagation is not backlog.
    """
    manifest=protocol.read_json(folder/'metrics_manifest.json');out=defaultdict(float)
    horizon=slots*1000;rate=plan['value']['entry']['control_link']['rate_bps']
    for name,desc in manifest['numeric_tables'].items():
        if not name.startswith('control_'):continue
        kind=name.removeprefix('control_');direction='ul' if kind in {'telemetry','cam'} else 'dl'
        cols={k:i for i,k in enumerate(desc['columns'])}
        for row in runtime.table_data(folder,desc):
            bits=int(row[cols['bits']]);start=int(row[cols['tx_start_us']]);end=int(row[cols['tx_end_us']])
            sent=0 if start<0 else min(bits,max(0,horizon-start)*rate/1e6)
            out[direction+'_offered_bits']+=bits;out[direction+'_serialized_bits']+=sent
            if end>=0 and end<=horizon:out[direction+'_completed_message_bits']+=bits
    seconds=slots/1000
    for direction in ('ul','dl'):
        for kind in ('offered','serialized','completed_message'):
            out[direction+'_'+kind+'_mbps']=out[direction+'_'+kind+'_bits']/seconds/1e6
    out['tx_outstanding_bits']=sum(out[d+'_offered_bits']-out[d+'_serialized_bits'] for d in ('ul','dl'))
    out['waiting_fifo_bits']=summary['guidance']['control_link']['queued_bits_at_end']
    if out['ul_serialized_bits']+out['dl_serialized_bits']>seconds*rate+1e-6:raise ValueError('shared link capacity exceeded')
    return dict(out)


def build(output,*,compile_pdf=True):
    from .metrics import read_samples
    root=runtime.root_path(output);plan=runtime.read_plan(root);runtime.verify_files(plan['freeze']['files'])
    source=protocol.ROOT/plan['scope_root'];compute=records(source/'compute_stage_data_preview.csv');memory=records(source/'memory_data_preview.csv')
    groups=defaultdict(list);episode_rows=[]
    for task in plan['tasks']:
        folder=runtime.completed(root,task)
        if folder is None:raise ValueError('all planned episodes required before table export')
        s=protocol.read_json(folder/'summary.json');m=s['mac'];signal=signaling(folder,s,plan,task['slots'])
        row=dict(task_id=task['task_id'],profile_id=task['profile_id'],backbone=task['backbone'],mac=task['mode'],seed=task['seed'],
            **signal,cohort=m['cohort_cycles'],granted=m['cohort_granted'],retry_drop=m['cohort_retry_drop'],censored=m['cohort_right_censored'],
            other_terminated=m['cohort_other_terminated'],attempts=m['attempts'],failures=m['failures'],backoff_slots=m['backoff_skipped_slots'],
            timeout_count=m['timeout_count'],timeout_unknown=m['timeout_unknown'],known_timeout_denominator=m['timeout_known_denominator'],
            deadline_miss=s['deadline_miss'],theta_expired_receipts=s['guidance']['theta_expired_receipts'],
            decision_to_access=read_samples(m['decision_to_access_us'],root).tolist(),request_to_access=read_samples(m['request_to_access_us'],root).tolist(),
            retries=read_samples(m['retries_per_cycle'],root).tolist())
        groups[(task['profile_id'],task['backbone'],task['mode'])].append(row)
        episode_rows.append({k:v for k,v in row.items() if k not in {'decision_to_access','request_to_access','retries'}})
    delivery=[]
    for (pid,agent,mac),rows in groups.items():
        pc=plan['profiles'][pid]
        totals={k:sum(r[k] for r in rows) for k in ['cohort','granted','retry_drop','censored','other_terminated','attempts','failures',
            'backoff_slots','timeout_count','timeout_unknown','known_timeout_denominator','deadline_miss','theta_expired_receipts']}
        samples={k:stats([v for r in rows for v in r[k]]) for k in ('decision_to_access','request_to_access','retries')}
        delivery.append(dict(profile_id=pid,n=pc['num_vehicles'],m=pc['num_channels'],backbone=agent,mac=mac,episodes=len(rows),**totals,
            failure_fraction=totals['failures']/totals['attempts'] if totals['attempts'] else None,
            **{k+'_mean':float(np.mean([r[k] for r in rows])) for k in ['ul_offered_mbps','dl_offered_mbps','ul_serialized_mbps','dl_serialized_mbps','tx_outstanding_bits','waiting_fifo_bits']},
            **{key+'_'+stat:value for key,ss in samples.items() for stat,value in ss.items()}))
    folder=root/'table';folder.mkdir(exist_ok=True)
    protocol.write_csv(folder/'compute_stages.csv',compute,root);protocol.write_csv(folder/'native_memory.csv',memory,root)
    protocol.write_csv(folder/'delivery_by_episode.csv',episode_rows,root);protocol.write_csv(folder/'delivery_grouped.csv',delivery,root)
    title='PREFLIGHT PREVIEW - 12 short episodes' if plan['mode']=='preflight' else 'Checkpoint stage-cost measurement - 36 frozen episodes'
    notes=['Timing panel: original W6 host measurements, 3000 calls/scope; cells show pooled p50 / p95 (ms).',
        'Shared BS stages are measured once per N/M. VT full B1 includes observation, mask, ESN (if used), Q and selection.',
        'RSS is sampled process peak. GPU is PyTorch allocated peak (driver/context excluded). Pilot checkpoints; no learning-quality claim.',
        'Delivery panel: simulated event time using original W6 conservative service budgets, not a new on-vehicle timing measurement.',
        'UL/DL rates cover whole episodes including warmup; serialized bits include a partial active message at the horizon.',
        'Latency is first nonzero decision release to first grant; pooled successful-cycle p50 / p95. It excludes pre-decision guidance acquisition.',
        'MAC cohorts exclude warmup. Show grants/cohort, retry drops and right censoring; no steady-state claim for these finite runs.',
        'Shared FIFO 25 Mbit/s; extra stack 0; priority reference versus synchronous slotted backoff (CW 4-32, 5 attempts/cycle).']
    lines=[r'\documentclass[8pt]{extarticle}',r'\usepackage[a4paper,landscape,margin=10mm]{geometry}',r'\usepackage{booktabs,array}',
        r'\pagestyle{empty}\setlength{\parindent}{0pt}\setlength{\tabcolsep}{4pt}',r'\begin{document}',r'{\large\bfseries '+title+r'}\par\smallskip',
        r'\textbf{A. Measured compute and native process memory}\par\smallskip',
        r'\begin{tabular}{llrrrrrrr}\toprule',r'N/M & Role & Aggregation & Cap & DQI & Occupancy & VT full B1 & RSS MiB & GPU MiB \\ \midrule']
    def fmt(value,scale=1):return 'NA' if value is None else f'{value/scale:.3f}'
    def pair(a,b,scale=1000):return fmt(a,scale)+' / '+fmt(b,scale)
    for pid in plan['freeze']['config']['compute_profile_ids']:
        pc=plan['profiles'][pid];n=pc['num_vehicles'];m=pc['num_channels']
        for role in ('server',*plan['freeze']['config']['backbones']):
            scopes=([f'aggregation_messages_{n}',f'cap_messages_{n}','dqi_full_B1','occupancy_full_BM'] if role=='server' else ['local_full_ready_epsilon0'])
            values=[]
            for scope in scopes:
                stat=next(r for r in compute if r['profile_id']==pid and r['role']==role and r['scope']==scope)
                values.append(pair(float(stat['p50_us']),float(stat['p95_us'])))
            cells=values+['--'] if role=='server' else ['--']*4+values
            mem=next(r for r in memory if r['profile_id']==pid and r['role']==role)
            label='BS' if role=='server' else ('ESN-DDQN' if role=='proposed_esn_ddqn' else 'DDQN')
            lines.append(' & '.join([f'{n}/{m}',label,*cells,fmt(float(mem['rss_peak_bytes']),1024**2),fmt(float(mem['cuda_allocated_peak_bytes']),1024**2)])+r' \\')
    lines += [r'\bottomrule\end{tabular}\par\medskip',r'\textbf{B. Finite delivery and contention (means across equal-duration environment episodes)}\par\smallskip',
        r'\begin{tabular}{lllrrrrrrr}\toprule',
        r'N/M & VT policy & MAC & UL/DL offered & UL/DL serialized & Fail \% & Retries & Access p50/p95 ms & Grants/cohort & Drop/censored \\',
        r' & & & (Mbit/s) & (Mbit/s) & & mean & & & \\ \midrule']
    for row in delivery:
        label='ESN-DDQN' if row['backbone']=='proposed_esn_ddqn' else 'DDQN'
        mode='priority' if row['mac']=='priority_winner' else 'backoff'
        lines.append(' & '.join([f'{row["n"]}/{row["m"]}',label,mode,
            pair(row['ul_offered_mbps_mean'],row['dl_offered_mbps_mean'],1),pair(row['ul_serialized_mbps_mean'],row['dl_serialized_mbps_mean'],1),
            fmt(None if row['failure_fraction'] is None else row['failure_fraction']*100),fmt(row['retries_mean']),
            pair(row['decision_to_access_p50'],row['decision_to_access_p95']),f'{row["granted"]}/{row["cohort"]}',f'{row["retry_drop"]}/{row["censored"]}'])+r' \\')
    lines += [r'\bottomrule\end{tabular}\par\smallskip',r'{\footnotesize '+r'\par '.join(notes)+r'\par}',r'\end{document}']
    tex=folder/'stage_cost_table.tex';tex.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    protocol.write_json(folder/'table_provenance.json',dict(title=title,mode=plan['mode'],freeze_hash=plan['freeze']['freeze_hash'],
        original_budget_hash=plan['freeze']['original_budget_hash'],complete_measurement=plan['mode']=='measurement',
        grouped_rows=len(delivery),episode_count=len(episode_rows),notes=notes),root)
    if compile_pdf:
        exe=shutil.which('pdflatex')
        if not exe:raise ValueError('pdflatex required for verified table export')
        proc=subprocess.run([exe,'-interaction=nonstopmode','-halt-on-error','-no-shell-escape',tex.name],cwd=folder,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=60)
        (folder/'render.log').write_bytes(proc.stdout)
        if proc.returncode or not (folder/'stage_cost_table.pdf').exists():raise ValueError('table PDF export failed; see render.log')
        if b'Overfull' in proc.stdout:raise ValueError('table layout overfull; inspect render.log')
    runtime.note(root,plan,'table_preview_ready' if plan['mode']=='preflight' else 'completed')
    return dict(pdf=str(folder/'stage_cost_table.pdf'),episodes=len(episode_rows),mode=plan['mode'])
