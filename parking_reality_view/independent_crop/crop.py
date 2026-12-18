import numpy as np,cv2
def middle(a,n):return [a[(2*i+1)*len(a)//(2*n)] for i in range(n)]
def bounds(box,w,h,mirror=False):
 l,t,r,b=box;x=(l+r)/2;y=(t+b)/2;k=.625*max(r-l,b-t)
 if mirror:x=w-x
 return max(0,int(np.floor(x-k))),max(0,int(np.floor(y-k))),min(w,int(np.ceil(x+k))),min(h,int(np.ceil(y+k)))
def tiles(rgb,boxes,mirror=False):
 h,w=rgb.shape[:2];out=[]
 for a in boxes:
  l,t,r,b=bounds(a,w,h,mirror);assert r>l and b>t;out.append(cv2.resize(rgb[t:b,l:r],(128,128),interpolation=cv2.INTER_AREA))
 return np.asarray(out,np.uint8)
def hist(t):return np.array([[np.bincount((v[:,:,k]//32).ravel(),minlength=8)/(128*128) for k in range(3)] for v in t],float).reshape(-1,24)
def train(x,y):
 x=np.asarray(x,float);y=np.asarray(y,float);mu=x.mean(0);sd=np.maximum(.01,x.std(0));z=(x-mu)/sd;w=np.where(y>0,.5/max(1,(y>0).sum()),.5/max(1,(y<0).sum()));assert len(set(y))==2;zm=w@z;ym=w@y;z-=zm;beta=np.linalg.solve((z.T*w)@z+.1*np.eye(x.shape[1]),z.T@(w*(y-ym)));return mu,sd,beta,ym-zm@beta
def score(f,t):m,s,b,c=f;return ((t-m)/s)@b+c
def choose(sc,ids,n):return sorted(ids[j] for j in sorted(range(len(ids)),key=lambda j:(-sc[j],ids[j]))[:n])

