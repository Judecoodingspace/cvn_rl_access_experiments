import csv
import numpy as np
from .protocol import ROOT,read,write,specification
from ..r5c1_framework_mve_v1.reporting import validate_score


def stability(records):
    points=[10000,12500,15000,17500,20000];by={r['checkpoint']:r for r in records}
    if not all(p in by for p in points):return dict(assessed=False,missing=[p for p in points if p not in by])
    a=[by[p]['score'] for p in points];g=np.array([s['goodput_mbps_per_VT'] for s in a]);l=np.array([s['overflow_PLR'] for s in a]);risk=np.array([s['PU_active_risk'] for s in a])
    checks=dict(goodput_range_over_mean=np.ptp(g)/max(g.mean(),1e-12)<=.05,PLR_range=np.ptp(l)<=.03,
        PU_risk_range=np.ptp(risk)<=.003,no_monotonic_risk_increase=not np.all(np.diff(risk)>0),useful_service=np.min(g)>=1.)
    return dict(assessed=True,operational_stability_passed=bool(all(checks.values())),points=points,
        checks={k:bool(v) for k,v in checks.items()},goodput_range_over_mean=float(np.ptp(g)/g.mean()),
        PLR_range=float(np.ptp(l)),PU_risk_range=float(np.ptp(risk)),
        claim='prespecified development-window stability only; no mathematical convergence or independent-test claim')


def render(root,technical=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    own=sorted([read(p) for p in (root/'tasks/B2/validation').glob('s*/*.json')],key=lambda x:x['checkpoint'])
    if not own:return None
    groups=[('DDQN power0.75',own,'#2166ac')]
    if not technical:
        base=ROOT/specification()['baseline_root'];by={r['checkpoint']:r for r in own};limit=own[-1]['checkpoint']
        for row,label,color in [('B2','DDQN power0.50','#888888'),('B1','HAR (retained)','#d97925')]:
            records=[]
            for point in specification()['baseline_points_available']:
                if point>limit:continue
                r=read(base/f'tasks/{row}/validation/s{point}/66224001.json');records.append(r)
                if point in by:
                    n=by[point];assert r['physical_hash']==n['physical_hash'] and r['control_cap_hash']==n['control_cap_hash']
                    for k in ['generated','pu_busy']:assert r['score']['counts'][k]==n['score']['counts'][k]
            groups.append((label,records,color))
    rows=[]
    for label,records,_ in groups:
        for r in records:
            s=r['score'];validate_score(s);c=s['counts']
            rows.append(dict(method=label,controlled=r['checkpoint'],goodput_mbps_per_VT=s['goodput_mbps_per_VT'],
                PLR_pct=100*s['overflow_PLR'],PU_risk_pct=100*s['PU_active_risk'],generated=c['generated'],dropped=c['dropped'],
                PU_violations=c['pu_violation'],PU_busy=c['pu_busy'],transmissions=c['transmissions'],attempts=c['attempts'],
                bits_per_transmission=s['served_bits']/max(1,c['transmissions']),mean_power_mW=s['executed_mw_sum']/max(1,c['transmissions']),
                physical_hash=r['physical_hash'],control_cap_hash=r['control_cap_hash']))
    out=root/'reports';out.mkdir(parents=True,exist_ok=True)
    with (out/'validation_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fig,axes=plt.subplots(1,3,figsize=(11,3.3))
    for ax,key,label,scale in zip(axes,['goodput_mbps_per_VT','overflow_PLR','PU_active_risk'],['Goodput (Mbps/VT)','Overflow PLR (%)','PU-active risk (%)'],[1,100,100]):
        for name,records,color in groups:
            ax.plot([r['checkpoint']/1000 for r in records],[r['score'][key]*scale for r in records],'o-',color=color,label=name,markersize=4)
        ax.set(xlabel='Controlled training slots (thousands)',ylabel=label);ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle('UL power0.75 | '+('Technical preflight only' if technical else 'Fresh DDQN training; same common cap and workload; baselines retained'),fontsize=10)
    fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(out/f'validation_curves.{ext}',dpi=180)
    plt.close(fig)
    result=stability(own);write(out/'stability.json',result)
    return dict(validation_records=len(own),baseline_records=sum(len(g[1]) for g in groups[1:]),stability=result,technical=technical)
