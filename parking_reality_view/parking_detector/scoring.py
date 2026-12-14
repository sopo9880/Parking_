"""Shared post-seal accounting. Position scores are never inferred from count agreement."""
from collections import Counter
from collections.abc import Iterable
import numpy as np
from scipy.optimize import linear_sum_assignment


def rate(a,b):
    return float(a/b) if b else None


def difference(p,y):
    err=np.asarray(p,dtype=np.int64)-np.asarray(y,dtype=np.int64)
    assert len(err) and err.ndim==1 and len(p)==len(y)
    return dict(n=len(err),reference=int(np.sum(y)),displayed=int(np.sum(p)),mae=float(abs(err).mean()),
                rmse=float(np.mean(err**2)**.5),exact=int(np.sum(err==0)),within_one=int(np.sum(abs(err)<=1)),
                absolute=int(abs(err).sum()),signed=int(err.sum()),under=int((err<0).sum()),over=int((err>0).sum()),
                max_abs=int(abs(err).max()))


def paired(p,baseline,y):
    left=abs(np.array(baseline)-np.array(y))
    right=abs(np.array(p)-np.array(y))
    return dict(better=int((left>right).sum()),worse=int((left<right).sum()),
                same=int((left==right).sum()),gained_exact=int(((left>0)&(right==0)).sum()),
                lost_exact=int(((right>0)&(left==0)).sum()))


def match_iou(iou,threshold):
    n=min(iou.shape)
    rows,cols=linear_sum_assignment(np.where(iou>=threshold,n+1+iou,0),maximize=True)
    return {int(i):int(j) for i,j in zip(rows,cols,strict=True) if iou[i,j]>=threshold}


def audit(boxes,gt,size,base,blind=None):
    from fuse import iou
    w,h=size
    values=iou(boxes,gt)
    hits=match_iou(values,.50)
    strict=match_iou(values,.75)
    ids=set(hits.values())
    if base is None:
        base=ids
    gained=ids-base
    lost=base-ids
    repeat=sum((values[i]>=.5).any() for i in range(len(boxes)) if i not in hits)
    truth=len(gt)
    pred=len(boxes)
    area=np.prod(gt[:,2:]-gt[:,:2],axis=1)*(864/max(w,h))**2
    ratios=gt/[w,h,w,h]
    margin=(ratios[:,:2]<=.01).any(1)|(ratios[:,2:]>=.99).any(1)
    ret=dict(tp=len(ids),tp75=len(strict),gained=len(gained),lost=len(lost),gt=truth,pred=pred,
             repeat=int(repeat),joint=int(pred==truth==len(ids)),joint75=int(pred==truth==len(strict)),
             count_only=int(pred==truth and len(ids)<truth))
    if blind is not None:
        assert not (base&blind)
        ret.update(blind=len(blind),blind_recovered=len(ids&blind),formerly_piece_only=len(gained-blind))
    for name,mask in [('small',area<32**2),('medium',(area>=32**2)&(area<96**2)),
                      ('large',area>=96**2),('edge',margin),('interior',~margin)]:
        refs=set(np.flatnonzero(mask))
        ret[name+'_n']=len(refs)
        ret[name+'_tp']=len(refs&ids)
        ret[name+'_gained']=len(refs&gained)
        ret[name+'_lost']=len(refs&lost)
    return ret,ids


def report(rows,method,ref='A'):
    p=[r[method]['pred'] for r in rows]
    y=[r[method]['gt'] for r in rows]
    b=[r[ref]['pred'] for r in rows]
    summary=difference(p,y)
    summary.update(paired(p,b,y))
    if 'tp' not in rows[0][method]:
        return summary
    agg=Counter()
    for row in rows:
        a=row[method]
        assert a['tp']==row[ref]['tp']+a['gained']-a['lost']
        assert a['tp75']<=a['tp']<=min(a['pred'],a['gt'])
        assert a['gt']==row[ref]['gt']
        agg.update(a)
    s=agg['tp']
    x,z=agg.pop('pred'),agg.pop('gt')
    summary.update(agg)
    summary.update(fp=x-s,fn=z-s,precision=rate(s,x),recall=rate(s,z),f1=rate(2*s,x+z),
                   f1_75=rate(2*agg['tp75'],x+z),
                   gained_joint=sum(r[method]['joint'] and not r[ref]['joint'] for r in rows),
                   lost_joint=sum(r[ref]['joint'] and not r[method]['joint'] for r in rows))
    for name in ['small','medium','large','edge','interior']:
        summary[name+'_recall']=rate(summary[name+'_tp'],summary[name+'_n'])
    return summary
