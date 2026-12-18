import numpy as np,cv2
from scipy.optimize import linear_sum_assignment

def iou(a,b):
 x=np.asarray(a,float).reshape(-1,4);y=np.asarray(b,float).reshape(-1,4);lo=np.maximum(x[:,None,:2],y[:,:2]);hi=np.minimum(x[:,None,2:],y[:,2:]);e=np.maximum(0,hi-lo).prod(2);den=(x[:,2:]-x[:,:2]).prod(1)[:,None]+(y[:,2:]-y[:,:2]).prod(1)-e;return np.divide(e,den,out=np.zeros_like(e),where=den>0)
def match(a,b):
 s=iou(a,b);valid=s>=.5;ri,cj=linear_sum_assignment(np.where(valid,min(s.shape)+1+s,0),maximize=True);return [(int(i),int(j)) for i,j in zip(ri,cj) if valid[i,j]]
def color(im,box):
 l,t,r,b=box;c=np.array([(l+r)/2,(t+b)/2]);e=np.array([r-l,b-t])*.3;x,y=np.maximum(0,np.ceil(c-e)).astype(int);u,v=np.minimum([im.shape[1],im.shape[0]],np.floor(c+e)+1).astype(int);patch=im[y:v,x:u]
 if patch.size//3<16:return None
 ab=cv2.cvtColor(np.ascontiguousarray(patch),cv2.COLOR_BGR2Lab)[:,:,1:3].reshape(-1,2);ind=ab[:,0].astype(int)//32*8+ab[:,1].astype(int)//32;h=np.bincount(ind,minlength=64)/len(ind);return np.sqrt(h),np.median(ab,axis=0)
def veto(x,y):
 if x is None or y is None:return False
 return np.sqrt(max(0,1-float(x[0]@y[0])))>=.55 and np.linalg.norm(x[1]-y[1])>=8
def unmatched(a,b,links):
 x={i for i,j in links};y={j for i,j in links};assert len(x)==len(y)==len(links);return [a[[i for i in range(len(a)) if i not in x]],b[[j for j in range(len(b)) if j not in y]]]
def proposals(a,b,im,jm,seed):
 link=match(a,b);vsel=[k for k,(i,j) in enumerate(link) if veto(color(im,a[i]),color(jm,b[j]))];rsel=sorted(np.random.default_rng(seed).choice(len(link),len(vsel),replace=False).astype(int).tolist()) if vsel else [];out={k:unmatched(a,b,[x for j,x in enumerate(link) if j not in z]) for k,z in [('G',set()),('V',set(vsel)),('R',set(rsel))]};return out,len(link),len(vsel)

