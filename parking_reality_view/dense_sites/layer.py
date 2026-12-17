"""No annotations, masks, camera identifiers or learned state in the advisory seam."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def rects(items):
    values = np.asarray(items,dtype=float)
    if values.size == 0:
        return values.reshape(-1,4)
    if (values.ndim!=2 or values.shape[1]!=4 or not np.isfinite(values).all()
        or (values[:,:2]>=values[:,2:]).any()):
        raise ValueError("expected positive finite xyxy boxes")
    return values


def overlap(x,y,inner=False):
    sides = np.minimum(x[:,None,2:],y[None,:,2:])-np.maximum(x[:,None,:2],y[None,:,:2])
    inter = np.maximum(sides,0).prod(2)
    sa = (x[:,2:]-x[:,:2]).prod(1)[:,None]
    sb = (y[:,2:]-y[:,:2]).prod(1)[None,:]
    return inter/(np.minimum(sa,sb) if inner else sa+sb-inter)


def match(iou,cut):
    # A single admissible edge is worth more than all the tie-breaks combined.
    cost = np.where(iou>=cut, min(iou.shape)+1.+iou, 0.)
    a,b = linear_sum_assignment(cost,maximize=True)
    return {int(i):int(j) for i,j in zip(a,b) if iou[i,j]>=cut}


def independent(boxes, cut):
    if cut is None:
        return rects(boxes)
    raw = np.array(boxes,dtype=float).reshape(-1,5)
    if not (0<=cut<=1 and np.isfinite(raw).all() and ((raw[:,4]>=0)&(raw[:,4]<=1)).all()):
        raise ValueError("bad confidence")
    return rects(raw[raw[:,4]>=cut,:4])


def additions(anchors, proposed):
    # Keep the baseline untouched; a duplicate must not masquerade as a recovered link.
    strong = overlap(proposed,anchors).max(axis=1,initial=0) >= .35
    nested = overlap(proposed,anchors,True).max(axis=1,initial=0) >= .70
    return proposed[~(strong|nested)]


def between(old, now):
    return match(overlap(now,old),.30)


def residual(old,now,past,present,base):
    """Only to measure counterfactual change alarms; never commit these actions."""
    left = np.vstack((old,past))
    right = np.vstack((now,present))
    used = set(base.values())
    a = [k for k in range(len(left)) if k not in used]
    b = [k for k in range(len(right)) if k not in base]
    extra = between(left[a],right[b])
    return {**base,**{b[i]:a[j] for i,j in extra.items()}}


def report(old, now, old_candidates, now_candidates, threshold):
    observed = [rects(old),rects(now)]
    proposed = [independent(items,threshold) for items in [old_candidates,now_candidates]]
    extra = [additions(i,v) for i,v in zip(observed,proposed)]
    links = between(*extra)
    inverse = {j:i for i,j in links.items()}
    def one(idx, paired):
        return dict(observed=observed[idx].tolist(),
                    review=[dict(box=b.tolist(),other=paired.get(k),
                                 state="estimated_link" if k in paired else "unknown")
                            for k,b in enumerate(extra[idx])])
    return dict(old=one(0,inverse),now=one(1,links))
