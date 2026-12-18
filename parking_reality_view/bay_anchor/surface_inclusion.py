import numpy as np,cv2
def matrix(points,polys):
    points=np.asarray(points,np.float32).reshape(-1,2);result=np.zeros((len(points),len(polys)),bool);comp=near=0
    if not len(points) or not polys:return result,comp,near
    for n in set(map(len,polys)):
        ids=[i for i,v in enumerate(polys) if len(v)==n]
        a=np.asarray([polys[i] for i in ids],np.float32).astype(float);b=np.roll(a,-1,axis=1);dx,dy=(b-a).transpose(2,0,1)
        x=points.astype(float)[:,None,None,0];y=points.astype(float)[:,None,None,1]
        xi=a[:,:,0];yi=a[:,:,1];xj=b[:,:,0];yj=b[:,:,1]
        cross=(x-xi)*dy-(y-yi)*dx
        on=(np.abs(cross)<1e-7)&(x>=np.minimum(xi,xj)-1e-9)&(x<=np.maximum(xi,xj)+1e-9)&(y>=np.minimum(yi,yj)-1e-9)&(y<=np.maximum(yi,yj)+1e-9)
        tmp=xi+(y-yi)*dx/np.where(dy==0,1,dy)
        hit=on.any(2)|(((yi>y)!=(yj>y))&(x<tmp)).sum(2).astype(int).__mod__(2).astype(bool)
        for j,idx in enumerate(ids):
            pol=np.asarray(polys[idx],np.float32);q=np.array([cv2.pointPolygonTest(pol,tuple(map(float,v)),False)>=0 for v in points])
            err=np.flatnonzero(q!=hit[:,j])
            for k in err:
                assert abs(cv2.pointPolygonTest(pol,tuple(map(float,points[k])),True))<1e-4;near+=1
            result[:,idx]=q;comp+=len(q)
    return result,comp,near

