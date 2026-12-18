"""Grid centers are at integer grid indices, image bounds lie at (-.5,-.5)."""
import numpy as np
from scipy.ndimage import gaussian_filter,maximum_filter
from scipy.optimize import linear_sum_assignment
R,C=72,128
Y,X=np.mgrid[:R,:C]
def grid(xy,shape):
    h,w=shape;return np.asarray(xy,dtype=float).reshape(-1,2)*[C/w,R/h]-.5
def zone_mask(xy,zone,shape):
    if zone is None:return np.ones(len(xy),bool)
    a=grid([[zone[0],zone[1]],[zone[0]+zone[2],zone[1]+zone[3]]],shape)
    return ((xy>=a[0])&(xy<=a[1])).all(axis=1)
def label(sp,shape):
    zone,ann=sp;li=[]
    for a in ann:
        poly=grid(np.array(a['segmentation'][0]).reshape(-1,2),shape)
        q=np.roll(poly,-1,axis=0);cross=poly[:,0]*q[:,1]-q[:,0]*poly[:,1];s=cross.sum()
        if abs(s)<1e-10:continue
        pos=((poly+q)*cross[:,None]).sum(axis=0)/(3*s)
        if zone_mask(pos[None],zone,shape)[0] and -.5<=pos[0]<C-.5 and -.5<=pos[1]<R-.5:
            li.append([*pos,min(4,.45*np.sqrt(abs(s)*.5)),int(a['category_id'])])
    return np.array(li).reshape(-1,4)
def target(a):
    d=np.zeros((R,C))
    for x,y in a[:,:2]:np.maximum(d,np.exp(-((X-x)**2+(Y-y)**2)/(2*1.5**2)),out=d)
    return d
def heat(points):
    d=np.zeros((R,C));a=np.round(np.asarray(points).reshape(-1,2)).astype(int)
    valid=((a>=[0,0])&(a<[C,R])).all(1);a=a[valid];np.add.at(d,(a[:,1],a[:,0]),1)
    return gaussian_filter(d,1.25,mode='constant')
def norm(d):
    z=np.maximum(np.asarray(d,float),0);m=z.max();return z/m if m>0 else z.copy()
def peaks(d,t,r):
    z=norm(d);ys,xs=np.nonzero((z>=t)&(z==maximum_filter(z,size=3,mode='constant')))
    ids=np.lexsort((xs,ys,-z[ys,xs]));q=[]
    for i in ids:
        x,y=xs[i],ys[i]
        if all((x-a)**2+(y-b)**2>=r*r for a,b in q):q.append((int(x),int(y)))
    return np.array(q,float).reshape(-1,2)
def matches(pred,truth):
    n,m=len(pred),len(truth)
    if not n or not m:return []
    dist=np.linalg.norm(pred[:,None]-truth[None,:,:2],axis=2)
    ok=dist<=truth[None,:,2]+1e-10;c=np.where(ok,dist,10*(min(n,m)+1))
    i,j=linear_sum_assignment(c);return [(int(a),int(b)) for a,b in zip(i,j) if ok[a,b]]
def metrics(tp,n,m):
    return [tp/n if n else 0,tp/m if m else 0,2*tp/(n+m) if n+m else 0]
def fit(xs,ys):
    x=np.concatenate(xs);y=np.concatenate(ys);mu=x.mean(0);sd=np.maximum(.01,x.std(0));z=(x-mu)/sd
    yi=y.mean();b=np.linalg.solve(z.T@z+(.1*len(z))*np.eye(z.shape[1]),z.T@(y-yi));return mu,sd,b,yi

