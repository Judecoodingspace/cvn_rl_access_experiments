import csv
from .protocol import ROOT,read,write,specification
from ..r5c1_common_mac_induced_v1.reporting import stability


def render(root,technical=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    own=sorted([read(p) for p in (root/'tasks/A2/validation').glob('s*/*.json')],key=lambda r:r['checkpoint'])
    if not own:return None
    baseline=[]
    if not technical:
        other=ROOT/specification()['baseline_run']/'tasks/A1/validation'
        for r in own:
            b=read(other/f's{r["checkpoint"]}/66224001.json')
            assert b['physical_hash']==r['physical_hash'] and b['score']['slots']==r['score']['slots']
            assert b['score']['counts']['generated']==r['score']['counts']['generated']
            assert b['score']['counts']['pu_busy']==r['score']['counts']['pu_busy']
            baseline.append(b)
    out=root/'reports';out.mkdir(parents=True,exist_ok=True);rows=[]
    for method,records in [('A1_common_MAC',baseline),('A2_common_MAC',own)]:
        for r in records:
            a=r['score'];rows.append(dict(method=method,controlled=r['checkpoint'],goodput_mbps_per_VT=a['goodput_mbps_per_VT'],
                PLR_pct=100*a['overflow_PLR'],PU_risk_pct=100*a['PU_active_risk'],PU_violations=a['counts']['pu_violation'],
                PU_busy=a['counts']['pu_busy'],dropped=a['counts']['dropped'],generated=a['counts']['generated']))
    with (out/'validation_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fig,axes=plt.subplots(1,3,figsize=(10.5,3.1))
    for ax,key,label,mult in zip(axes,['goodput_mbps_per_VT','overflow_PLR','PU_active_risk'],
        ['Goodput (Mbps/VT)','Overflow PLR (%)','PU-active risk (%)'],[1,100,100]):
        for records,color,name in [(baseline,'#f58518','Induced Q-learning'),(own,'#4c78a8','Proposed DDQN')]:
            if records:ax.plot([r['checkpoint']/1000 for r in records],[r['score'][key]*mult for r in records],'o-',color=color,label=name,markersize=4)
        ax.set(xlabel='Controlled slots (thousands)',ylabel=label);ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle('Common queue/service MAC | '+('Technical smoke' if technical else 'Paired development learning curves'),fontsize=11)
    fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(out/f'validation_curves.{ext}',dpi=180)
    plt.close(fig)
    result=stability(own);write(out/'stability.json',result)
    return dict(validation_records=len(own),baseline_records=len(baseline),stability=result,technical=technical)
