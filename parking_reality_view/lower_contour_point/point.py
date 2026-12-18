import math,numpy as np
def lower(mask,x=0,y=0,frac=.1):
    v,u=np.nonzero(mask)
    if not len(v):return None
    b=int(v.max());h=b-int(v.min())+1;m=v>=b-math.ceil(h*frac)+1
    return [float(x+.5+np.median(u[m])),float(y+.5+np.median(v[m]))]
def med_hist(h):
    n=sum(h);idx=lambda r:next(i for i,v in enumerate(np.cumsum(h)) if v>r)
    return (idx((n-1)//2)+idx(n//2))/2
def ref_hist(mask,x=0,y=0,frac=.1):
    cnt=np.count_nonzero(mask,axis=1);ii=np.flatnonzero(cnt)
    if not len(ii):return None
    top,bot=map(int,(ii[0],ii[-1]));lo=bot-int(math.ceil((bot-top+1)*frac))+1;cut=mask[lo:bot+1];return [x+.5+med_hist(np.count_nonzero(cut,axis=0)),y+.5+lo+med_hist(np.count_nonzero(cut,axis=1))]
def boxpt(b):
    x,y,r,s=b;return [(x+r)/2,y+.95*(s-y)]
def reg_error(ans,ref,gt):
    if ans is None:return None
    x,y,r,s=gt;return math.dist(ans,ref)/math.hypot(r-x,s-y)

