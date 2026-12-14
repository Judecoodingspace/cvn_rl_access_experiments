"""Double-precision scores, effective ranking counts and transient cohorts."""
import numpy as np
from scipy.special import logsumexp
from scipy.stats import rankdata
from .targets import UPDATES,DECISIONS


def score(pred, target, kind, ranking=False):
    p,y = np.asarray(pred,float),np.asarray(target,float)
    if p.shape != y.shape or p.ndim != 2 or not len(p):
        raise ValueError('nonempty matched [time,channel] arrays required')
    if not np.isfinite(p).all() or not np.isfinite(y).all() or np.any((p<0)|(p>1)|(y<0)|(y>1)):
        raise ValueError('invalid score input')
    squared = float(np.square(p-y).sum())
    n = int(p.size)
    if kind == 'occupancy':
        clipped = np.clip(p,1e-7,1-1e-7)
        loss = float(-(y*np.log(clipped)+(1-y)*np.log1p(-clipped)).sum())
        correct = int(((p>=.5) == y.astype(bool)).sum())
        return dict(bce=loss/n,accuracy=correct/n,brier=squared/n,idle_fraction=float(y.mean()),
                    raw=dict(bce_sum=loss,correct=correct,brier_sum=squared,count=n))
    q = np.exp(y-logsumexp(y,axis=1,keepdims=True))
    cp = np.clip(p,1e-6,1-1e-6)
    logits = np.log(cp)-np.log1p(-cp)
    log_r = logits-logsumexp(logits,axis=1,keepdims=True)
    loss = float(-(q*log_r).sum())
    entropy = float(-(q*(y-logsumexp(y,axis=1,keepdims=True))).sum())
    valid = np.ptp(y,axis=1)>1e-8
    top = np.abs(y[np.arange(len(y)),np.argmax(p,axis=1)]-y.max(axis=1))<=1e-8
    out = dict(mse=squared/n,listnet=loss/len(y),entropy=entropy/len(y),ranking_kl=(loss-entropy)/len(y),
        zero_fraction=float((y==0).mean()),one_fraction=float((y==1).mean()),
        constant_rows=int((~valid).sum()),ranking_valid_rows=int(valid.sum()),
        tieaware_top1=float(top[valid].mean()) if valid.any() else None,
        top1_all_rows_diagnostic=float(top.mean()),
        target_top_tie_rows=int(((np.abs(y-y.max(axis=1,keepdims=True))<=1e-8).sum(axis=1)>1).sum()),
        raw=dict(squared_sum=squared,scalar_count=n,listnet_sum=loss,entropy_sum=entropy,row_count=len(y)))
    if ranking:
        good = valid & (np.ptp(p,axis=1)>1e-8)
        if good.any():
            rp,ry = rankdata(p[good],axis=1),rankdata(y[good],axis=1)
            rp -= rp.mean(axis=1,keepdims=True); ry -= ry.mean(axis=1,keepdims=True)
            rho = (rp*ry).sum(axis=1)/np.sqrt((rp*rp).sum(axis=1)*(ry*ry).sum(axis=1))
            out['spearman'] = float(rho.mean())
        else:
            out['spearman'] = None
        out['spearman_valid_rows'] = int(good.sum())
    return out


def markov_diagnostic(probability, idle, updates, first_markov):
    take = np.asarray(updates)>=first_markov
    if not take.any():
        return None
    p = np.asarray(probability,float)[take]
    previous = idle[np.asarray(updates)[take]-1]
    truth_p = np.where(previous,.92,.12)
    clipped = np.clip(p,1e-7,1-1e-7)
    kl = truth_p*np.log(truth_p/clipped)+(1-truth_p)*np.log((1-truth_p)/(1-clipped))
    return dict(role='offline_known_mechanism_not_model_input',count=int(p.size),
        conditional_excess_brier=float(np.square(p-truth_p).mean()),bernoulli_kl=float(kl.mean()))


def summarize(dqi, occ, y, idle, case):
    held_d,held_o = np.repeat(dqi,10,axis=0),np.repeat(occ,10,axis=0)
    targets_o = idle[DECISIONS].astype(float)
    fresh = dict(dqi=score(dqi,y[::10],'dqi',True),occupancy=score(occ,targets_o[::10],'occupancy'))
    held = dict(dqi=score(held_d,y,'dqi'),occupancy=score(held_o,targets_o,'occupancy'))
    segments = []
    changes = [2200,3700] if case == 'M3' else [2700] if case == 'J1' else []
    if changes:
        cohorts = [(f'bin_{start}',start,min(start+500,5200)) for start in range(200,5200,500)]
        for index,change in enumerate(changes):
            stop = changes[index+1] if index+1<len(changes) else 5200
            for lo,hi in [(0,100),(100,500),(500,1000),(1000,5200)]:
                cohorts.append((f'after_{change}_{lo}_{hi}',change+lo,min(change+hi,stop)))
        crossing = np.zeros(len(DECISIONS),bool)
        for t in changes:
            crossing |= (DECISIONS<t)&(DECISIONS+99>=t)
        masks = [(name,(DECISIONS>=lo)&(DECISIONS<hi)) for name,lo,hi in cohorts]
        masks += [('future_window_crosses_change',crossing),('future_window_within_regime',~crossing)]
        for name,mask in masks:
            for role,pd,po,times in [('held',held_d,held_o,DECISIONS),('fresh',dqi,occ,UPDATES)]:
                chosen = mask if role == 'held' else mask[::10]
                if chosen.any():
                    ty = y if role == 'held' else y[::10]
                    to = targets_o if role == 'held' else targets_o[::10]
                    segments.append(dict(cohort=name,role=role,rows=int(chosen.sum()),
                        dqi=score(pd[chosen],ty[chosen],'dqi'),occupancy=score(po[chosen],to[chosen],'occupancy')))
                else:
                    segments.append(dict(cohort=name,role=role,rows=0,dqi=None,occupancy=None,reason='empty_cohort'))
    first = 1 if case == 'P3' else 2700 if case == 'J1' else 99999
    analytic = markov_diagnostic(occ,idle,UPDATES,first)
    if case in ['P3','J1']:
        last = np.repeat(UPDATES,10)
        eligible = last>=first
        d = DECISIONS-last+1
        star = .6+(idle[last-1].astype(float)-.6)*(.8**d[:,None])
        analytic['held_same_information_excess_brier'] = float(np.square(held_o[eligible]-star[eligible]).mean())
        analytic['held_count'] = int(eligible.sum()*10)
    return dict(fresh=fresh,held=held,segments=segments,analytic=analytic)
