import numpy as np
def ious(b):
 b=np.asarray(b,float).reshape(-1,4);area=np.prod(b[:,2:]-b[:,:2],axis=1);wh=np.maximum(0,np.minimum(b[:,None,2:],b[None,:,2:])-np.maximum(b[:,None,:2],b[None,:,:2]));v=wh.prod(axis=2);den=area[:,None]+area[None,:]-v;return np.divide(v,den,out=np.zeros_like(v),where=den>0)
def decide(boxes,masks,conf):
 n=len(conf);assert len(boxes)==len(masks)==n;r=ious(boxes);sizes=np.count_nonzero(masks,axis=(1,2));order=sorted(range(n),key=lambda i:(-float(conf[i]),i));m=np.zeros_like(r,dtype=bool);checks=0
 for i in range(n):
    for j in np.where(r[i,:i]>=.25)[0]:
       a,b=sorted((int(sizes[i]),int(sizes[j])))
       if a==0 or 2*a<b:continue
       # Cross-check intersection size with the complementary union identity.
       inter=int(np.count_nonzero(masks[i]&masks[j]));assert inter==a+b-int(np.count_nonzero(masks[i]|masks[j]));checks+=1;m[i,j]=m[j,i]=10*inter>=7*a
 def run(control):
    keep=[];lost=[]
    for i in order:
       src=next((j for j in keep if control[i,j]),None)
       if src is None:keep.append(i)
       else:lost.append([i,src])
    return sorted(keep),lost
 b,be=run(r>=.50);g,ge=run(m);low=sorted(range(n),key=lambda i:(float(conf[i]),i))[:len(ge)];ls=set(low)
 return {'O':list(range(n)),'B':b,'M':g,'Q':[i for i in range(n) if i not in ls]},dict(B=be,M=ge),checks
def calc(groups):
 v={a:{k:sum(z[a][k]for z in groups.values())for k in next(iter(groups.values()))[a]}for a in 'OBMQ'};m=v['M'];o=v['O'];b=v['B'];q=v['Q']
 fp=lambda t:t['pred']-t['pairs50']
 return dict(total=v,criteria=[fp(o)-fp(m)>=10,o['pairs50']-m['pairs50']<=2,o['pairs75']-m['pairs75']<=2,m['pairs50']>b['pairs50'],fp(q)-fp(m)>=5,m['count_abs']<=o['count_abs']])
