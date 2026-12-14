"""Independent audit: deliberately does not import production scoring code."""
import math
import numpy as np


def independent(predictions, targets, kind):
    p,y = np.asarray(predictions,float),np.asarray(targets,float)
    if p.shape != y.shape or p.size == 0:
        raise ValueError('empty or unequal scoring inputs')
    if kind == 'occupancy':
        loss,squared,correct = 0.,0.,0
        for a,b in zip(p.ravel(),y.ravel()):
            cp = min(max(float(a),1e-7),1-1e-7)
            loss -= b*math.log(cp)+(1-b)*math.log1p(-cp)
            squared += (a-b)**2
            correct += (a>=.5) == bool(b)
        return dict(bce=loss/p.size,brier=squared/p.size,accuracy=correct/p.size)
    squared = math.fsum(float((a-b)**2) for a,b in zip(p.ravel(),y.ravel()))
    loss,ent = [],[]
    for a,b in zip(p,y):
        exp_y = [math.exp(float(v)-max(b)) for v in b]
        q = [v/sum(exp_y) for v in exp_y]
        cp = [min(max(float(v),1e-6),1-1e-6) for v in a]
        s = [math.log(v/(1-v)) for v in cp]
        normalizer = max(s)+math.log(sum(math.exp(v-max(s)) for v in s))
        loss.append(-sum(v*(w-normalizer) for v,w in zip(q,s)))
        ent.append(-sum(v*math.log(v) for v in q))
    return dict(mse=squared/p.size,listnet=math.fsum(loss)/len(p),entropy=math.fsum(ent)/len(p))


def compare(predictions, targets, kind, scored):
    reference = independent(predictions,targets,kind)
    errors = {k:abs(v-scored[k]) for k,v in reference.items()}
    for k,error in errors.items():
        if error > 1e-10*max(1,abs(reference[k])):
            raise ValueError(f'independent score disagrees: {kind}/{k}/{error}')
    return errors
