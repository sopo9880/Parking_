import numpy as np,cv2
METHODS='EQMO';ARMS='NBXDF'
def degrade(x,side,seed):
 a=cv2.GaussianBlur(x,(0,0),4.);b=x.copy();cut=x.shape[1]//2;col=slice(0,cut) if side==0 else slice(cut,None);b[:,col]=a[:,col];n=np.random.default_rng(seed).normal(0,8,x.shape);clip=lambda v:np.clip(np.rint(v),0,255).astype(np.uint8);return dict(N=x,B=b,X=clip(b+n),D=clip(.55*x+n),F=a)
def regions(y):
 h,w=y.shape;return [y[i*h//2:(i+1)*h//2,j*w//2:(j+1)*w//2] for i in range(2) for j in range(2)]
def energy(y):
 a=y.astype(float);border=np.s_[4:-4,4:-4];l=np.abs(cv2.Laplacian(a,cv2.CV_64F,ksize=1)[border]).mean();g=sum(np.abs(cv2.Sobel(a,cv2.CV_64F,i,1-i,ksize=3)[border]).mean() for i in (0,1));return l,l/(g+1)
def plain(y):
 a=y.astype(float);h,w=a.shape;p=lambda i,j:a[4+i:h-4+i,4+j:w-4+j];l=np.abs(p(-1,0)+p(1,0)+p(0,-1)+p(0,1)-4*p(0,0)).mean();gx=p(-1,1)+2*p(0,1)+p(1,1)-p(-1,-1)-2*p(0,-1)-p(1,-1);gy=p(1,-1)+2*p(1,0)+p(1,1)-p(-1,-1)-2*p(-1,0)-p(-1,1);return l,l/(1+np.abs(gx).mean()+np.abs(gy).mean())
def compare(v):
 v=np.array(v).reshape(2,2);return (v<.65*v[:,::-1]).flatten()
def rules(x,audit=False):
 a=regions(x);b=regions(cv2.medianBlur(x,3));u=np.array([energy(v) for v in a]);m=np.array([energy(q) for q in b]);pred={k:compare(v) for k,v in zip('EQM',(u[:,0],u[:,1],m[:,1]))};pred['O']=np.zeros(4,bool)
 if audit:
    for v,z in zip(a+b,np.vstack((u,m))):assert np.allclose(plain(v),z,rtol=1e-12,atol=1e-12)
 for k,out in pred.items():assert out.size==4 and (out.reshape(2,2).sum(1)<=1).all()
 return pred

