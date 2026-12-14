import csv
import numpy as np
from .protocol import read,write,specification


def stability(records):
    spec=specification()['stability'];by={r['checkpoint']:r for r in records}
    points=spec['tail_points']
    if not all(p in by for p in points):return dict(assessed=False,missing=[p for p in points if p not in by])
    scores=[by[p]['score'] for p in points]
    g=np.array([x['goodput_mbps_per_VT'] for x in scores]);l=np.array([x['overflow_PLR'] for x in scores]);risk=np.array([x['PU_active_risk'] for x in scores])
    checks=dict(goodput_range_over_mean=float(np.ptp(g)/max(g.mean(),1e-12))<=spec['goodput_range_over_mean_max'],
        PLR_range=float(np.ptp(l))<=spec['PLR_absolute_range_max'],
        PU_risk_range=float(np.ptp(risk))<=spec['PU_risk_absolute_range_max'],
        no_monotonic_risk_increase=not bool(np.all(np.diff(risk)>0)),
        useful_service=bool(np.min(g)>=spec['minimum_goodput_mbps_per_VT']))
    return dict(assessed=True,operational_stability_passed=all(checks.values()),checks=checks,
        points=points,goodput_range_over_mean=float(np.ptp(g)/max(g.mean(),1e-12)),
        PLR_range=float(np.ptp(l)),PU_risk_range=float(np.ptp(risk)),
        claim='one-development-trajectory operational stability only; no mathematical or across-training-seed guarantee')


def render(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    files=sorted((root/'tasks/A1/validation').glob('s*/*.json'))
    records=sorted([read(p) for p in files],key=lambda x:x['checkpoint'])
    if not records:return None
    out=root/'reports';out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for r in records:
        a=r['score'];rows.append(dict(controlled=r['checkpoint'],goodput_mbps_per_VT=a['goodput_mbps_per_VT'],
            PLR_pct=100*a['overflow_PLR'],PU_risk_pct=100*a['PU_active_risk'],
            PU_violations=a['counts']['pu_violation'],PU_busy=a['counts']['pu_busy'],
            generated=a['counts']['generated'],dropped=a['counts']['dropped'],online_predictor_updates=r['online_predictor_updates']))
    with (out/'validation_summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    fig,axes=plt.subplots(1,3,figsize=(10.5,3.1))
    for ax,key,label in zip(axes,['goodput_mbps_per_VT','PLR_pct','PU_risk_pct'],['Goodput (Mbps/VT)','Overflow PLR (%)','PU-active risk (%)']):
        ax.plot([r['controlled']/1000 for r in rows],[r[key] for r in rows],'o-',color='#f58518',markersize=4)
        ax.set(xlabel='Cumulative controlled slots (thousands)',ylabel=label);ax.grid(alpha=.2)
    fig.suptitle('Induced Q-learning | Common queue/service MAC | Development validation',fontsize=11)
    fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(out/f'validation_curves.{ext}',dpi=180)
    plt.close(fig)
    result=stability(records);write(out/'stability.json',result)
    return dict(validation_records=len(records),stability=result)
