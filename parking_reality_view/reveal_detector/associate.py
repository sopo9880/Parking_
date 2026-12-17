"""Geometry shared by inference and the primary scorer. Annotation windows are scorer-only."""
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from common import require


def rects(xs):
    out = np.asarray(xs,dtype=float).reshape(-1,4)
    require(np.isfinite(out).all() and (out[:,2:]>out[:,:2]).all(), 'invalid box')
    return out


def area(boxes):
    return (boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1])


def overlap(a,b,inner=False):
    left = np.maximum(a[:,None,0],b[None,:,0])
    top = np.maximum(a[:,None,1],b[None,:,1])
    right = np.minimum(a[:,None,2],b[None,:,2])
    bottom = np.minimum(a[:,None,3],b[None,:,3])
    inter = np.maximum(0.,right-left)*np.maximum(0.,bottom-top)
    x,y = area(a)[:,None],area(b)[None,:]
    denom = np.minimum(x,y) if inner else x+y-inter
    return np.divide(inter,denom,out=np.zeros_like(inter),where=denom>0)


def match(mat,thresh):
    """One extra eligible match is worth more than all IoU tie-breaks."""
    require(0<thresh<=1,'bad threshold')
    x,y = linear_sum_assignment(np.where(mat>=thresh,min(mat.shape)+1+mat,0.),maximize=True)
    return {int(i):int(j) for i,j in zip(x,y) if mat[i,j]>=thresh}


def difference(before,now,boxes):
    """Mean absolute change inside the central 80% of a proposed box."""
    require(before.shape==now.shape and before.dtype==now.dtype==np.uint8, 'unaligned input')
    # Integral image of B+G+R. 64 bit accumulator including large images.
    d = cv2.absdiff(before,now).astype(np.float32).sum(2)
    integral = cv2.integral(d,sdepth=cv2.CV_64F)
    off = (boxes[:,2:]-boxes[:,:2])*.1
    left,top = np.floor(boxes[:,:2]+off).astype(int).T
    right,bottom = np.ceil(boxes[:,2:]-off).astype(int).T
    sums = integral[bottom,right]-integral[bottom,left]-integral[top,right]+integral[top,left]
    return sums/((bottom-top)*(right-left)*765.)


def unmatched(now,before,cut):
    accepted = match(overlap(now,before),cut)
    return np.array([k not in accepted for k in range(len(now))],dtype=bool)


def current_only(detections,cut):
    a = np.asarray(detections,float).reshape(-1,5)
    a = a[a[:,4]>=cut]
    a = a[np.argsort(-a[:,4],kind='stable')]
    mat = overlap(a[:,:4],a[:,:4])
    keep = np.ones(len(a),dtype=bool)
    for k in range(len(a)):
        if keep[k]:
            keep[k+1:] &= mat[k,k+1:]<=.50
    return a[keep,:4]


def snap(candidates,observed):
    """Correct a center's extent, but never let two queries claim the same observation."""
    out = candidates.copy()
    idx = match(overlap(out,observed),.35)
    for i,j in idx.items():
        out[i] = observed[j]
    return out


def augment(observed,candidates):
    """Only append distinct current proposals; no reuse of old boxes."""
    if not len(observed):
        return candidates.copy()
    want = (overlap(candidates,observed).max(1)<.35)&(overlap(candidates,observed,True).max(1)<.7)
    return np.vstack((observed,candidates[want]))


def decide(pair,cut):
    a,b = rects(pair['I0']),rects(pair['I'])
    out = dict(loc={'I':b,'H':rects(pair['H'])})
    for arm in ('T','S'):
        peaks = current_only(pair['all'+arm],cut['all'+arm])
        out['loc']['A' if arm=='T' else 'L'] = augment(b,peaks)
        out['loc']['P' if arm=='T' else 'J'] = peaks
    for key,now,before in (('in',b,a),('out',a,b)):
        lack = unmatched(now,before,cut['B'])
        d = np.asarray(pair[key+'D'])
        require(d.shape==(len(now),), 'bad color support')
        change = dict(B=now[lack],C=now[lack|(d>=cut['C'])])
        for arm in ('T','S','N'):
            raw = current_only(pair[key+arm],cut['T' if arm=='N' else arm])
            change[arm] = snap(raw,now)
            if arm=='T':
                change['R'] = raw
        out[key] = change
    return out


def json_arrays(res):
    return {op:{k:v.tolist() for k,v in arms.items()} for op,arms in res.items()}


def window(boxes,zone,inside=False):
    x,y,w,h = zone
    tl,br = boxes[:,:2],boxes[:,2:]
    if not inside:
        tl = br = .5*(tl+br)
    return ((tl>=[x,y])&(br<=[x+w,y+h])).all(1)


def truth(record):
    a = np.asarray(record['cars'],dtype=object).reshape(-1,6)
    b = a[:,:4].astype(float)
    b[:,2:] += b[:,:2]
    ids = list(a[:,4])
    valid = len(set(ids))==len(ids) and all(isinstance(k,int) and k>0 for k in ids)
    return rects(b),ids,valid,a[:,5].astype(float)
