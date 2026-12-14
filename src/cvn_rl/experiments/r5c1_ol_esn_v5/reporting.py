"""Matched completed-budget curves; reference records remain byte-exact."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ..r5c1_framework_v1.protocol import read
from ..r5c1_framework_mve_v1.reporting import validate_score


def render(root):
    root=Path(root);out=root/'reports';out.mkdir(parents=True,exist_ok=True)
    new=[read(p) for p in (root/'tasks/A2/validation').glob('s*/*.json')]
    max_point=max([r['checkpoint'] for r in new],default=0)
    groups={'Induced Q (reused)':(root/'references/A1/validation','#a45b2a'),
        'Proposed DDQN v4 (reused)':(root/'references/A2_v4/validation','#777777'),
        'Proposed ESN-DDQN v5 (new)':(root/'tasks/A2/validation','#2166ac')}
    records=[]
    for label,(folder,color) in groups.items():
        records += [dict(read(p),label=label,color=color) for p in folder.glob('s*/*.json')
                    if read(p)['checkpoint']<=max_point]
    metrics=[('goodput_mbps_per_VT','Goodput (Mbps/VT)',1),('overflow_PLR','Overflow PLR (%)',100),('PU_active_risk','PU-active risk (%)',100)]
    rows=[]
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for r in records:
        s=r['score'];validate_score(s)
        rows.append({'method':r['label'],'controlled':r['checkpoint'],'seed':r['seed'],
            **{k:s[k] for k,_,_ in metrics},'CL_per_attempt':s['CL_per_attempt'],
            'served_bits':s['served_bits'],**s['counts'],'physical_hash':r['physical_hash']})
    for ax,(key,title,scale) in zip(axes,metrics):
        for label,(_,color) in groups.items():
            rs=sorted([r for r in records if r['label']==label],key=lambda x:x['checkpoint'])
            if rs:ax.plot([r['checkpoint'] for r in rs],[scale*r['score'][key] for r in rs],'o-',label=label,color=color)
        ax.set_ylabel(title);ax.set_xlabel('Controlled training slots');ax.grid(alpha=.2)
        ticks=[x for x in [0,5000,10000,15000,20000] if x<=max_point]
        ax.set_xticks(ticks,['0' if x==0 else f'{x//1000}k' for x in ticks])
    axes[0].legend(fontsize=7)
    fig.suptitle('OL single-backbone check: unchanged v4 controls; one initialization, one validation trajectory',fontsize=10)
    for ext in ['png','svg']:fig.savefig(out/f'validation_curves.{ext}',dpi=160)
    plt.close(fig)
    if rows:
        with (out/'validation_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    p=root/'tasks/A2/training_snapshot.json';windows=read(p)['training_windows'] if p.exists() else []
    fig,axes=plt.subplots(1,3,figsize=(12,3.5),layout='constrained')
    for ax,key,title in zip(axes,['attempts','contention_lost','reward'],['Attempts / VT-slot','Contention loss / attempt','Reward / VT-slot']):
        values=[w['reward_per_VT_slot'] if key=='reward' else w['counts'][key]/max(1,w['counts']['attempts'] if key=='contention_lost' else 10*w['slots']) for w in windows]
        ax.plot([w['controlled'] for w in windows],values,color='#2166ac');ax.set_ylabel(title);ax.set_xlabel('Controlled slots');ax.grid(alpha=.2)
    for ext in ['png','svg']:fig.savefig(out/f'diagnostics.{ext}',dpi=160)
    plt.close(fig)
    return {'new_records':len(new),'all_matched_records':len(records),'last_controlled':max_point,'output':str(out)}
