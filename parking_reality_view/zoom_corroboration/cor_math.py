import numpy as np
from scipy.optimize import linear_sum_assignment
def iou(a,b,mini=False):
 a=np.asarray(a,float).reshape(-1,4);b=np.asarray(b,float).reshape(-1,4);o=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(2);x=np.maximum(0,a[:,2:]-a[:,:2]).prod(1)[:,None];y=np.maximum(0,b[:,2:]-b[:,:2]).prod(1)[None];den=np.minimum(x,y) if mini else x+y-o;return np.divide(o,den,out=np.zeros_like(o),where=den>0)
def clean(box,score,core,crop,h):
 b=np.array(box,float).reshape(-1,4)+np.tile(crop[:2],2);score=np.asarray(score);xy=(b[:,:2]+b[:,2:])/2;mask=((xy>=core[:2])&(xy<core[2:])).all(1);hist=np.asarray(h).reshape(-1,4);keep=[]
 for i in np.flatnonzero(mask):
    a=b[i:i+1]
    if len(hist) and ((iou(a,hist)>=.30)|(iou(a,hist,True)>=.65)).any():continue
    keep.append(i);hist=np.vstack((hist,a))
 return b[keep],score[keep]
def selections(a,sc,v):
 e=iou(a,v);r,c=linear_sum_assignment(np.where(e>=.5,min(e.shape)+1+e,0),maximize=True);yes=r[e[r,c]>=.5];q=np.argsort(-np.asarray(sc),kind='stable')[:len(yes)]
 return dict(A=np.arange(len(a)),B=np.sort(yes),Q=np.sort(q),T=np.flatnonzero(np.asarray(sc)>=.5))

