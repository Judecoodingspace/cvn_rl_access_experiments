"""Scores and causal baselines; no access to a test condition's true parameters."""
import numpy as np
from scipy.stats import rankdata
from cvn_rl.experiments.r5c4_ood_v2.metrics import score
from .data import UPDATES


def evaluate(p,y,task):
    p,y=np.asarray(p,np.float64),np.asarray(y,np.float64)
    if task=='dqi':
        s=score(p,y,'dqi',True)
        for k in ['raw','listnet','entropy','ranking_kl','top1_all_rows_diagnostic']:
            s.pop(k,None)
        s['mae']=float(np.abs(p-y).mean())
        # Tolerance to discount numerical but physically negligible label distinctions.
        meaningful=np.ptp(y,axis=1)>.01
        s['meaningful_ranking_rows']=int(meaningful.sum())
        s['meaningful_top1']=None
        s['meaningful_top1_random_tie_expectation']=None
        s['top1_set_uniform_expectation']=None
        if meaningful.any():
            yy,pp=y[meaningful],p[meaningful]
            top_set=np.abs(yy-yy.max(1,keepdims=True))<=1e-8
            s['meaningful_top1']=float(top_set[np.arange(len(yy)),pp.argmax(1)].mean())
            pred_set=np.abs(pp-pp.max(1,keepdims=True))<=1e-8
            s['meaningful_top1_random_tie_expectation']=float(((pred_set&top_set).sum(1)/pred_set.sum(1)).mean())
            s['top1_set_uniform_expectation']=float(top_set.mean(1).mean())
        return s
    s=score(p,y,'occupancy'); s.pop('raw',None)
    s['ece']=0.; bins=[]
    for i in range(10):
        mask=(p>=i/10)&(p<((i+1)/10) if i<9 else p<=1)
        count=int(mask.sum())
        meanp=float(p[mask].mean()) if count else None
        observed=float(y[mask].mean()) if count else None
        if count:
            s['ece']+=count/p.size*abs(meanp-observed)
        bins.append(dict(bin=i,count=count,probability=meanp,frequency=observed))
    s['calibration']=bins
    return s


def causal_markov(idle,updates=UPDATES,history=50):
    # Jeffreys smoothing from exactly the same finite causal history as the neural model.
    result=[]
    for u in updates:
        past=idle[u-history:u]
        a,b=past[:-1],past[1:]
        p_idle_given_idle=(((a==1)&(b==1)).sum(0)+.5)/((a==1).sum(0)+1)
        p_idle_given_busy=(((a==0)&(b==1)).sum(0)+.5)/((a==0).sum(0)+1)
        result.append(np.where(past[-1],p_idle_given_idle,p_idle_given_busy))
    return np.asarray(result)


def baselines(task,arrays,train_mean):
    y=arrays['y']
    out={'neutral_half':np.full(y.shape,.5), 'train_constant':np.broadcast_to(train_mean,y.shape).copy()}
    if task=='dqi':
        out['causal_past100ms']=arrays['persistence']
    else:
        last=arrays['idle'][UPDATES-1].astype(float)
        out['last_state_hard']=last
        out['last_state_smoothed']=np.where(last,.99,.01)
        out['causal_markov50']=causal_markov(arrays['idle'])
    return out


def independent(p,y,task):
    # Deliberately independent scalar reductions, separate from production score().
    import math
    a=np.asarray(p,float).ravel(); b=np.asarray(y,float).ravel()
    mse=math.fsum((float(u)-float(v))**2 for u,v in zip(a,b))/len(a)
    if task=='dqi':
        return dict(mse=mse,mae=math.fsum(abs(float(u)-float(v)) for u,v in zip(a,b))/len(a))
    cp=[min(max(float(v),1e-7),1-1e-7) for v in a]
    bce=-math.fsum(float(v)*math.log(u)+(1-float(v))*math.log1p(-u) for u,v in zip(cp,b))/len(a)
    return dict(bce=bce,brier=mse,accuracy=sum((u>=.5)==bool(v) for u,v in zip(a,b))/len(a))


def label_distribution(a):
    y=a['y']
    out=dict(zero_fraction=float((y==0).mean()),one_fraction=float((y==1).mean()),
             near_zero_fraction=float((y<.01).mean()),near_one_fraction=float((y>.99).mean()),
             target_quantiles=np.quantile(y,[0,.01,.1,.5,.9,.99,1]).tolist(),
             no_channel_difference_rows=int((np.ptp(y,axis=1)<=1e-8).sum()),
             meaningful_ranking_rows=int((np.ptp(y,axis=1)>.01).sum()),total_rows=len(y))
    if 'z' in a:
        out['raw_z_mbps_quantiles']=np.quantile(a['z'],[0,.01,.1,.5,.9,.99,1]).tolist()
        out['raw_clip_fraction']=float((a['z']>=.7980265021324158).mean())
    return out
