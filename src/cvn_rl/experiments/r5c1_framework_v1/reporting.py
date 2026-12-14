import numpy as np
from .metrics import pool


def summarize(rows):
    per_repeat=[]; summaries=[]; paired=[]
    for row in ['A1','A2','B1','B2']:
        values=[]
        for r in range(1,6):
            records=[x for x in rows if x['row']==row and x['repeat']==r]
            if len(records)!=10 or len({x['seed'] for x in records})!=10:
                raise ValueError('each trained repeat needs 10 distinct final episodes')
            value=pool([x['score'] for x in records]); value.update(row=row,repeat=r)
            per_repeat.append(value); values.append(value)
        for metric in ['goodput_mbps_per_VT','overflow_PLR','PU_active_risk']:
            a=[x[metric] for x in values]
            summaries.append({'row':row,'metric':metric,'mean':None if None in a else float(np.mean(a)),
                              'sample_SD':None if None in a else float(np.std(a,ddof=1))})
    for first,second in [('A1','A2'),('B1','B2')]:
        for metric in ['goodput_mbps_per_VT','overflow_PLR','PU_active_risk']:
            differences=[]
            for r in range(1,6):
                a=next(x for x in per_repeat if x['row']==first and x['repeat']==r)[metric]
                b=next(x for x in per_repeat if x['row']==second and x['repeat']==r)[metric]
                differences.append(None if a is None or b is None else b-a)
            paired.append({'panel':first[0],'metric':metric,'Proposed_minus_external':differences,
                           'mean':None if None in differences else float(np.mean(differences)),
                           'sample_SD':None if None in differences else float(np.std(differences,ddof=1))})
    return {'per_repeat':per_repeat,'summary':summaries,'paired':paired}


def stability(points):
    if set(points)!={200000,250000,300000}:
        raise ValueError('stability requires the three registered checkpoints')
    values=[pool(points[s]) for s in sorted(points)]
    good=[v['goodput_mbps_per_VT'] for v in values]; loss=[v['overflow_PLR'] for v in values]
    degenerate=not all(v is not None and v>0 for v in good)
    relative=None if degenerate else float(np.ptp(good)/max(np.mean(good),1e-12))
    plr=None if None in loss else float(np.ptp(loss))
    return {'goodput_relative_range':relative,'PLR_range':plr,'degenerate':degenerate,
            'diagnostic_stable':not degenerate and plr is not None and relative<=.05 and plr<=.05}
