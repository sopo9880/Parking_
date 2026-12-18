import numpy as np
from scipy.optimize import linear_sum_assignment
def boxes(s):return np.asarray(s,float).reshape(-1,4)
def overlap(a,b,smin=False):
    a,b=boxes(a),boxes(b);s=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(2)
    ar=np.maximum(0,a[:,2:]-a[:,:2]).prod(1)[:,None];br=np.maximum(0,b[:,2:]-b[:,:2]).prod(1)[None,:];base=np.minimum(ar,br) if smin else ar+br-s
    return np.divide(s,base,out=np.zeros_like(s),where=base>0)
def agree(left,right):
    a,b=boxes(left),boxes(right);m=overlap(a,b);n=min(m.shape)
    rr,cc=linear_sum_assignment(np.where(m>=.55,n+1.+m,0.),maximize=True)
    pairs=sorted([(-m[i,j],int(i),int(j)) for i,j in zip(rr,cc) if m[i,j]>=.55])
    return [(a[i]+b[j])*.5 for _,i,j in pairs]
def screened(candidate,H):
    kept=[];past=boxes(H).copy()
    for b in boxes(candidate):
        if not len(past) or not np.any((overlap([b],past)[0]>=.30)|(overlap([b],past,True)[0]>=.65)):
            kept.append(b);past=np.vstack((past,b))
    return boxes(kept)
def cores(shape):
    h,w=shape;dx,dy=int(round(w/12)),int(round(h/12));a=[]
    for y,b in [(0,h//2),(h//2,h)]:
        for x,r in [(0,w//2),(w//2,w)]:a.append(((x,y,r,b),(max(0,x-dx),max(0,y-dy),min(w,r+dx),min(h,b+dy))))
    return a
def undo(a,core,crop,flip):
    z=boxes(a).copy();x,y,r,b=crop
    if flip:z[:,[0,2]]=r-x-z[:,[2,0]]
    z+=np.array([x,y,x,y]);ctr=(z[:,:2]+z[:,2:])*.5;u,v,p,q=core
    return z[(ctr[:,0]>=u)&(ctr[:,0]<p)&(ctr[:,1]>=v)&(ctr[:,1]<q)]
def combine(H,M,W,R):
    h,m,w,r=(np.asarray(x,float) for x in (H,M,W,R));d=np.maximum(0,m-h)
    return {'H':h,'M':m,'R':h+r,'B':h+w,'L':h+np.minimum(w,d),'U':h+np.where(w>0,d,0)}
