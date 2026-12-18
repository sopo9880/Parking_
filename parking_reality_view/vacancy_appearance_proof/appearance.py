"""Unlabelled, per-location visual evidence. Neither prototypes nor arrays leave the local PC."""
import numpy as np,cv2
def feature(gray,xyxy):
    H,W=gray.shape;a,b,c,d=xyxy;cx,cy=(a+c)*.5*W,(b+d)*.5*H
    hw,hh=.35*(c-a)*W,.35*(d-b)*H
    x0,x1=max(0,int(np.floor(cx-hw))),min(W,int(np.ceil(cx+hw)));y0,y1=max(0,int(np.floor(cy-hh))),min(H,int(np.ceil(cy+hh)))
    if x1<=x0 or y1<=y0:raise ValueError('empty crop')
    z=cv2.resize(gray[y0:y1,x0:x1],(12,8),interpolation=cv2.INTER_AREA).astype(np.float32).ravel();z-=np.median(z)
    return np.clip(z/max(8.,float(np.median(np.abs(z)))),-3.,3.)

def profiles(allfeat,hit,dates):
    # One vote per date, so a long sequence of repeated pictures cannot dominate a prototype.
    daily={}
    for day in sorted(set(dates)):
        ident=np.asarray(dates)==day
        for v in (0,1):
            idx=np.flatnonzero(ident&(hit==v))
            if len(idx)>=2:daily[day,v]=np.median(allfeat[idx],axis=0)
    return [np.array([p for (day,b),p in daily.items() if b==v],dtype=np.float32) for v in (0,1)]
def corroborate(z,daily):
    if min(map(len,daily))<3:return False,None
    distances=[]
    for cat in daily:
        d=np.abs(cat-z).mean(1);distances.append(float(np.median(np.partition(d,2)[:3])))
    return bool(distances[0]<.75*distances[1]),distances

