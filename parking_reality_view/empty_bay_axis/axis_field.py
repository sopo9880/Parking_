import numpy as np
def unit(v):
 n=np.linalg.norm(v);return np.array([1.,0.]) if n<1e-10 else v/n
def spatial(p,by_day):
 centers=np.concatenate([c for _,c,x in by_day]);vec=np.concatenate([x for _,c,x in by_day]);glob=unit(vec.mean(0));res=[]
 for pt in p:
    distances=np.linalg.norm(centers-pt,axis=1);n=vec[np.argmin(distances)];days=0;vv=[]
    for date,cent,ax in by_day:
        d2=((cent-pt)**2).sum(1);days+=int(np.any(d2<=16+1e-12));w=np.exp(-d2/72.)
        if w.sum()>=1e-8:vv.append(np.average(ax,axis=0,weights=w))
    z=np.mean(vv,axis=0) if vv else glob;res.append(dict(D=glob.tolist(),N=n.tolist(),H=unit(z).tolist(),coherence=float(np.linalg.norm(z)),days=int(days)))
 return res
def options(pred,m):
 idx=[i for i,v in enumerate(m) if v<.5];t=[i for i in idx if pred[i]['days']>=2 and pred[i]['coherence']>=.75]
 return dict(D=idx,N=idx,H=idx,T=t,Q=sorted(idx,key=lambda i:(m[i],i))[:len(t)])

