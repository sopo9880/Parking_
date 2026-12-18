import numpy as np,cv2,warnings
def score(gray):
    a=gray.astype(np.float32);best=np.zeros_like(a)
    for ang in np.arange(6)*np.pi/6:
        u,v=np.cos(ang),np.sin(ang);ker=np.zeros((13,13),np.float32)
        for z in range(-6,7):ker[int(round(v*z))+6,int(round(u*z))+6]+=1/13
        c=cv2.filter2D(a,-1,ker)
        for d in (2,4):
            dx,dy=round(-v*d),round(u*d)
            x=np.roll(c,(dy,dx),(0,1));y=np.roll(c,(-dy,-dx),(0,1))
            best=np.maximum(best,np.minimum(c-x,c-y))
    best[:16]=0;best[-16:]=0;best[:,:16]=0;best[:,-16:]=0
    return best
def select(mat):
    n=mat.size//100;idx=np.flatnonzero(mat>0);r=np.zeros_like(mat,dtype=np.uint8)
    chosen=idx[np.argsort(-mat.ravel()[idx],kind='stable')[:n]];r.ravel()[chosen]=1;return r
def maps(scores,occluded):
    a=np.stack(scores);valid=~np.stack(occluded).astype(bool);n=valid.sum(0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);v=np.nanmedian(np.where(valid,a,np.nan),axis=0)
    v=np.where(n>=3,np.nan_to_num(v),0)
    return np.stack([select(a[0]),select(np.median(a,axis=0)),select(v)]),int((n>=3).sum())
def measure(pred,target,roi):
    from scipy.ndimage import distance_transform_edt as dist
    p=(pred!=0)&roi;t=(target!=0)&roi
    def hits(x,y):
        if not x.any() or not y.any():return 0
        d=dist(~y);n=int((d[x]<=3).sum())
        # Independent explicit disk dilation (closed radius 3).
        yy,xx=np.mgrid[-3:4,-3:4];q=cv2.dilate(y.astype(np.uint8),((xx*xx+yy*yy)<=9).astype(np.uint8),borderType=cv2.BORDER_CONSTANT)
        assert int(q[x].sum())==n;return n
    return [int(p.sum()),hits(p,t),int(t.sum()),hits(t,p)]

