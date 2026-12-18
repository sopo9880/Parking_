import numpy as np,cv2
METH='ZTEDG'
def axis_vectors(im):
 f=np.array(im,np.float32);return [np.mean(abs(cv2.Sobel(f,cv2.CV_32F,1,0,ksize=3)),axis=0),np.mean(abs(cv2.Sobel(f,cv2.CV_32F,0,1,ksize=3)),axis=1)]
def pack(v):
 v=np.asarray(v,np.float32);v=v[:len(v)//4*4].reshape(-1,4).mean(1);a,b=np.percentile(v,[1,99]);return np.clip(np.rint((v-a)*255/max(1e-9,b-a)),0,255).astype(np.uint8)
def fit(u,v,lim):
 u=np.asarray(u,np.float64);v=np.asarray(v,np.float64);sh=np.arange(-lim,lim+1);sc=[]
 for s in sh:
    a=u[max(0,-s):min(len(u),len(u)-s)];b=v[max(0,s):min(len(v),len(v)+s)];a=a-a.mean();b=b-b.mean();d=np.linalg.norm(a)*np.linalg.norm(b);sc.append(float(a@b/d) if d>1e-12 else -1.)
 sc=np.array(sc);j=np.lexsort((sh,abs(sh),-sc))[0];gap=float(sc[j]-max(sc[abs(sh-sh[j])>1]));return float(sh[j]),float(sc[j]),gap
def solve(a,b):
 src,dst=axis_vectors(a),axis_vectors(b);pr=[fit(u,v,32) for u,v in zip(src,dst)];qs=[pack(v) for v in src];qq=[fit(u,pack(v),8) for u,v in zip(qs,dst)]
 w=cv2.createHanningWindow((a.shape[1],a.shape[0]),cv2.CV_32F);T,_=cv2.phaseCorrelate(np.array(a,np.float32),np.array(b,np.float32),w)
 D=[4*z[0] for z in qq];G=D if all(z[1]>=.45 and z[2]>=.06 for z in qq) else None
 return dict(Z=[0.,0.],T=list(T),E=[z[0] for z in pr],D=D,G=G),sum(x.nbytes for x in qs)

