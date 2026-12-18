"""Integer image-plane evidence. No labels or private sources."""
import numpy as np

def bounds(size):
    w,h=size
    if w<16 or h<12:raise ValueError('screen smaller than grid')
    x=np.arange(17)*w//16;y=np.arange(13)*h//12
    return x,y
def cells(img):
    h,w=img.shape;x,y=bounds((w,h))
    t=np.pad(np.cumsum(np.cumsum(img,axis=1,dtype=np.int64),axis=0),((1,0),(1,0)))
    grid=t[np.ix_(y,x)]
    ans=grid[1:,1:]-grid[1:,:-1]-grid[:-1,1:]+grid[:-1,:-1]
    # Independent, non-overlapping row/column reduction
    direct=np.add.reduceat(np.add.reduceat(img,x[:-1],axis=1,dtype=np.int64),y[:-1],axis=0)
    assert np.array_equal(ans,direct) and int(ans.sum())==int(img.sum())
    return ans.ravel()
def areas(size):
    x,y=bounds(size);return (np.diff(y)[:,None]*np.diff(x)).ravel()
def inside(size,zone):
    if zone is None:return np.ones(192,bool)
    l,t,w,h=zone;x,y=bounds(size)
    return ((x[:-1]>=l)[None,:]&(x[1:]<=l+w)[None,:]&(y[:-1]>=t)[:,None]&(y[1:]<=t+h)[:,None]).ravel()
def classify(counts,ar,roi):
    u,y,c,h=(np.array(v)*4>=ar for v in counts);votes=u.astype(int)+c+h;m=votes>=2; keep=(votes==3)|(votes==0)
    ids=np.flatnonzero(roi)
    margin=np.abs(4*np.array(counts[0])-ar)/ar
    n=np.sum(~keep[ids]);order=ids[np.lexsort((ids,margin[ids]))];q=np.ones(len(ar),bool);q[order[:n]]=False
    assert np.sum(keep[ids])==np.sum(q[ids])
    return dict(U=u,Y=y,C=c,H=h,M=m),dict(D=keep,Q=q)
def counts(truth,pred,used):
    t=truth[used];p=pred[used];return list(map(int,[len(t),sum(t),sum(p),sum(p&t)]))
def independent(truth,pred,used):
    a=[0]*4
    for t,p,k in zip(truth,pred,used):
        if k:
            a[0]+=1;a[1]+=bool(t);a[2]+=bool(p);a[3]+=bool(t and p)
    return a

