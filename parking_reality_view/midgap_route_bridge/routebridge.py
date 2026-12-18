import numpy as np
from scipy.spatial import cKDTree
from collections import Counter
ARMS='LHGK'
def basis(b):
 b=np.asarray(b,float)
 if b.shape!=(4,2)or not np.isfinite(b).all():raise ValueError('four observed positions needed')
 p,a,z,q=b;ch=(a+z)/2;v=a-p;w=q-z;h=ch+.5*(v-w);vec=np.r_[a/12,(z-a)/4,v/2,w/2];return ch,h,vec
def train(obs,mid,clip):
 x=np.stack([basis(v)[2]for v in obs]);y=np.stack([m-basis(v)[1]for v,m in zip(obs,mid,strict=True)]);c=np.array(clip);return [(cKDTree(x[:,i:]),x[:,i:],y,c)for i in (2,0)]
def bridge(model,b):
 l,h,v=basis(b);z={};ok={}
 for a,first,(tree,x,y,c) in zip('GK',(2,0),model,strict=True):
    w=v[first:];idx=sorted(tree.query_ball_point(w,2.0),key=lambda i:(float(np.dot(x[i]-w,x[i]-w)),i))[:7];valid=len(idx)>=5 and len(set(c[idx]))>=2;z[a]=h+np.median(y[idx],axis=0)if valid else h;ok[a]=valid
 return dict(L=l,H=h,**z),ok
def cases(x,n):
 for t in range(5,len(x)-25,30):
    b=x[[t-5,t,t+20,t+25],:n,:];valid=np.isfinite(b).all(axis=(0,2))
    for j in np.flatnonzero(valid):yield t,int(j),b[:,j,:].copy()
def add(v,k,obs,gt):
 er=float(np.linalg.norm(obs-gt));assert np.isclose(er,np.hypot(*(obs-gt)));e=int(np.rint(er*1000));d=v.setdefault(k,{});d[str(e)]=d.get(str(e),0)+1
def pct(c,p):
 a=sorted((int(v),n)for v,n in c.items());tot=sum(n for v,n in a)
 if tot==0:return None
 i=int(np.ceil(tot*p));r=0
 for v,n in a:
    r+=n
    if r>=i:return v
def summarize(rows):
 from collections import defaultdict
 out={}
 for group in ('all','moving','near','bent','K_supported'):
    zs=[r[group]for r in rows];b={}
    for a in ARMS:
       c=Counter()
       for z in zs:c.update(z.get(a,{}))
       N=sum(c.values());b[a]=dict(n=N,mae_m=sum(int(x)*n for x,n in c.items())/max(1,N)/1000,median_mm=pct(c,.5),p90_mm=pct(c,.9),half_m=sum(n for x,n in c.items()if int(x)<=500))
    out[group]=b
 mov=out['moving'];allv=out['all'];bent=out['bent'];l=mov['L'];h=mov['H'];g=mov['G'];k=mov['K'];flags=[k['mae_m']<=.9*l['mae_m'],k['mae_m']<=.95*h['mae_m'],k['half_m']>=h['half_m']+.05*k['n'],k['mae_m']<=.97*g['mae_m'],out['K_supported']['K']['n']>=.5*k['n'],bent['K']['n']>0 and bent['K']['mae_m']<=.8*bent['L']['mae_m']]
 return dict(slices=out,criteria=flags)

