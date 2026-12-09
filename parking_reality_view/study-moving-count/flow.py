"""Check whether feature points on the observed vehicle move with its box."""
import cv2 as cv
import numpy as np


def supported(previous,current,before,after):
    if previous is None:
        return False
    reduction=4.
    l,t,r,b=before.rect/reduction
    dx,dy=r-l,b-t
    if min(dx,dy)<5:
        return False
    # Compensate a uniform lighting shift without treating it as object motion.
    delta=current.astype(np.int16)-previous.astype(np.int16)
    brightness=float(np.median(delta))
    if abs(brightness)>14:
        return False
    compensated=np.clip(current.astype(np.float32)-brightness,0,255).astype(np.uint8)
    shift, response=cv.phaseCorrelate(previous.astype(np.float32),compensated.astype(np.float32))
    global_shift=np.array(shift) if response>=.15 and np.linalg.norm(shift)<=5 else np.zeros(2)
    shift=(after.anchor-before.anchor)/reduction-global_shift
    absolute=float(np.linalg.norm(shift))
    if absolute<1:
        return False
    pad=max(7,min(26,int(absolute+8)))
    x0=max(0,int(l)-pad)
    y0=max(0,int(t)-pad)
    x1=min(previous.shape[1],int(r)+pad)
    y1=min(previous.shape[0],int(b)+pad)
    orig=previous[y0:y1,x0:x1]
    next_=compensated[y0:y1,x0:x1]
    if min(orig.shape)<12:
        return False
    mask=np.zeros(orig.shape,np.uint8)
    lx,rx=max(0,int(l+.12*dx)-x0),max(0,int(r-.12*dx)-x0)
    ty,by=max(0,int(t+.10*dy)-y0),max(0,int(b-.15*dy)-y0)
    mask[ty:by,lx:rx]=255
    points=cv.goodFeaturesToTrack(orig,maxCorners=24,qualityLevel=.015,minDistance=3,mask=mask)
    if points is None or len(points)<5:
        return False
    now,valid,_=cv.calcOpticalFlowPyrLK(orig,next_,points,None,winSize=(13,13),maxLevel=2)
    if now is None or valid is None:
        return False
    back,back_valid,_=cv.calcOpticalFlowPyrLK(next_,orig,now,None,winSize=(13,13),maxLevel=2)
    if back is None or back_valid is None:
        return False
    original=points[:,0]
    reliable=(valid[:,0]>0)&(back_valid[:,0]>0)&(np.linalg.norm(original-back[:,0],axis=1)<1.1)
    if reliable.sum()<5:
        return False
    motion=now[reliable,0]-original[reliable]-global_shift
    along=motion@(shift/absolute)
    transverse=np.abs(motion[:,0]*shift[1]-motion[:,1]*shift[0])/absolute
    compatible=(along>=max(.65,absolute*.25))&(transverse<=np.maximum(1.4,along*.9))
    return compatible.sum()>=4 and compatible.mean()>=.54
