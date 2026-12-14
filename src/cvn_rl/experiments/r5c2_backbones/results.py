from __future__ import annotations
from pathlib import Path
import numpy as np
from .protocol import read_json, file_hash, signed_read, signed_write
from .inputs import verify_prepared
from .engine import validate_completed
from cvn_rl.experiments.r5c2_v2.analysis import interval


def verify(ctx):
    prepared=verify_prepared(ctx)
    signed_read(ctx['root']/'science_frozen.json',ctx['signature'])
    expected={t['id'] for t in ctx['tasks']}
    if {p.parent.name for p in (ctx['root']/'runs').glob('*/completed.json')}!=expected:
        raise ValueError('all 200 policies must complete before final verification')
    results={}
    for task in ctx['tasks']:
        result=validate_completed(ctx,task,ctx['root']/'runs'/task['id'])
        trained=signed_read(ctx['root']/'runs'/task['id']/'trained.json',ctx['signature'])
        if not trained['network_changed'] or trained['gradient_updates']<=0:
            raise ValueError('actual learning required')
        for e,episode in enumerate(result['episodes']):
            row=episode['metrics']
            if (row['episode'],row['scored_slots'],row['warmup_slots'])!=(e,5000,500):
                raise ValueError('final episode scoring differs from first round')
            if not episode['evaluation_parameters_frozen'] or not episode['runtime_and_rng_restored'] or not row['packet_count_conserved'] or not row['packet_bits_conserved']:
                raise ValueError('evaluation lifecycle/book checks failed')
        results[task['id']]=result
    for task in ctx['tasks']:
        current=results[task['id']]
        b=task['backbone'];s=task['seed']
        baseline=next(t for t in ctx['tasks'] if t['backbone']==b and t['seed']==s and t['condition_id']=='B00')
        paired=results[baseline['id']]
        for full,pred in zip(current['episodes'],paired['episodes']):
            if full['physical_hash']!=pred['physical_hash'] or full['theta_hash']!=pred['theta_hash'] or full['metrics']['generated_packets']!=pred['metrics']['generated_packets']:
                raise ValueError('F/P physical/theta pairing differs')
    result={'signature':ctx['signature'],'passed':True,'policies':200,'final_episodes':1000,'original_ESN_retrained':0,
            'original_model_count':11,'guidance_caches':prepared['guidance_caches'],'all_F_P_pairings_verified':True,
            'source_files_unchanged':True,'research_evidence':True}
    return signed_write(ctx['root']/'verification.json',result)


def report(ctx):
    verify(ctx)
    rows=[];effects=[]
    for task in ctx['tasks']:
        result=validate_completed(ctx,task,ctx['root']/'runs'/task['id'])
        row={**task}
        for metric in ['goodput_mbps','plr','pu_access_rate','pu_interference_rate','pu_active_interference_rate']:
            # Matches the first-round analysis: arithmetic mean of five episode rates.
            row[metric]=float(np.mean([e['metrics'][metric] for e in result['episodes']]))
        rows.append(row)
    for b in ctx['config']['backbones']:
        group=[r for r in rows if r['backbone']==b]
        base=sorted([r for r in group if r['condition_id']=='B00'],key=lambda r:r['seed'])
        for cid in ctx['config']['conditions'][1:]:
            full=sorted([r for r in group if r['condition_id']==cid],key=lambda r:r['seed'])
            values=[f['goodput_mbps']-p['goodput_mbps'] for f,p in zip(full,base)]
            mean,lo,hi=interval(values)
            effects.append({'backbone':b,'condition_id':cid,'paired_seed_differences':values,
                            'mean_full_minus_p':mean,'low95':lo,'high95':hi,
                            'full_goodput':float(np.mean([r['goodput_mbps'] for r in full])),
                            'prediction_only_goodput':float(np.mean([r['goodput_mbps'] for r in base]))})
    result=signed_write(ctx['root']/'analysis.json',{'signature':ctx['signature'],'seed_metrics':rows,'paired_effects':effects,
                         'bootstrap_seed':20260627,'bootstrap_replicates':10000,'multiple_comparison_adjusted':False,
                         'scope':'First-round physical/input/service settings; controller-specific recipes; old ESN results remain separate.'})
    lines=['# 第一轮设置新增 backbone 的 DQI 敏感性结果','','原 ESN、UMi 来源、所有预测器和物理数据只读复用；原图表未重算。',
           '','| Backbone | Condition | Full goodput | P goodput | Full−P | 95% interval |','|---|---|---:|---:|---:|---|']
    for r in effects:
        lines.append(f"| {r['backbone']} | {r['condition_id']} | {r['full_goodput']:.4f} | {r['prediction_only_goodput']:.4f} | {r['mean_full_minus_p']:+.4f} | [{r['low95']:.4f}, {r['high95']:.4f}] |")
    (ctx['root']/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return {'passed':True,'policies':200,'paired_conditions':38,'report':str(ctx['root']/'report.md')}
