"""All three metrics, with unchanged baseline data explicitly marked as reused."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ..r5c1_framework_v1.protocol import read
from ..r5c1_framework_mve_v1.reporting import validate_score

METRICS=[('goodput_mbps_per_VT','Goodput (Mbps/VT)'),('overflow_PLR','Overflow PLR'),('PU_active_risk','PU-active risk')]
LABELS={'A1':'Induced Q (reused)','A2':'Proposed v4 (new)','B1':'HAR-MCP-MDDPG (reused)','B2':'Proposed v4 (new)'}


def render(root,technical=False):
    root=Path(root);out=root/'reports';out.mkdir(parents=True,exist_ok=True)
    records=[read(p) for p in (root/'tasks').glob('*/validation/s*/*.json')]
    summary=[];raw=[]
    for r in sorted(records,key=lambda x:(x['row'],x['checkpoint'])):
        s=r['score'];validate_score(s)
        common={'row':r['row'],'controlled':r['checkpoint'],'seed':r['seed'],'score_slots':s['slots'],
                'origin':'reused_v3_baseline' if r['row'] in ['A1','B1'] else 'new_v4_proposed'}
        summary.append(dict(common,**{k:s[k] for k,_ in METRICS}))
        raw.append(dict(common,served_bits=s['served_bits'],**s['counts'],
                        physical_hash=r['physical_hash'],control_cap_hash=r['control_cap_hash']))
    for name,data in [('validation_summary.csv',summary),('raw_counts.csv',raw)]:
        if data:
            with (out/name).open('w',newline='',encoding='utf-8') as f:
                w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for i,rows in enumerate([['A1','A2'],['B1','B2']]):
        for j,(metric,label) in enumerate(METRICS):
            ax=axes[i,j]
            for row,color in zip(rows,['#a45b2a','#2166ac']):
                points=sorted([r for r in records if r['row']==row],key=lambda x:x['checkpoint'])
                if points:ax.plot([r['checkpoint'] for r in points],[r['score'][metric] for r in points],
                                  'o-',color=color,label=LABELS[row],alpha=.65 if row in ['A1','B1'] else 1)
            ax.set_title('Overlay' if i==0 else 'Underlay');ax.set_ylabel(label);ax.set_xlabel('Controlled training slots')
            ax.set_xticks([0,5000,10000,15000,20000],['0','5k','10k','15k','20k']);ax.set_xlim(-500,20500)
            ax.grid(alpha=.2)
            if j==0 and ax.lines:ax.legend(fontsize=8)
    fig.suptitle('TECHNICAL PREFLIGHT — separate seeds, not performance evidence' if technical else
        'V4: two newly trained proposed rows; native baselines reused at matched budgets\nOne training initialization per row; one fixed validation trajectory; missing points stay blank',fontsize=10)
    for suffix in ['png','svg']:fig.savefig(out/f'validation_curves.{suffix}',dpi=150)
    plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for i,row in enumerate(['A2','B2']):
        p=root/'tasks'/row/'training_snapshot.json';windows=read(p)['training_windows'] if p.exists() else []
        for j,(key,label) in enumerate([('attempts','Attempts / VT-slot'),('contention_lost','Contention loss / attempt'),('reward','Reward / VT-slot')]):
            def val(w):
                if key=='reward':return w['reward_per_VT_slot']
                return w['counts'][key]/(max(1,w['counts']['attempts']) if key=='contention_lost' else 10*w['slots'])
            axes[i,j].plot([w['controlled'] for w in windows],[val(w) for w in windows],color='#2166ac')
            axes[i,j].set_title(row);axes[i,j].set_ylabel(label);axes[i,j].set_xlabel('Controlled training slots');axes[i,j].grid(alpha=.2)
    fig.suptitle('New v4 training diagnostics; no smoothing or synthetic convergence',fontsize=11)
    for suffix in ['png','svg']:fig.savefig(out/f'diagnostics.{suffix}',dpi=150)
    plt.close(fig)
    return {'validation_records':len(records),'new_validation_records':sum(r['row'] in ['A2','B2'] for r in records),
            'reused_baseline_records':sum(r['row'] in ['A1','B1'] for r in records),'output':str(out)}
