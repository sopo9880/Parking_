import numpy as np,csv,io
from collections import defaultdict
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
ARM=['B','R','F','OB','OR','OF']
def timeline(b,lo):
 vals=defaultdict(set);n=0
 for r in csv.DictReader(io.StringIO(b.decode())):
    ts=int(r['global_time'])-lo;assert 0<=ts<60000 and ts%200==0;pt=(float(r['global_x']),float(r['global_y']));assert np.isfinite(pt).all();vals[(ts//200,int(r['vehicle_id']))].add(pt);n+=1
 ix={v:i for i,v in enumerate(sorted({j for t,j in vals}))};x=np.full((300,len(ix),2),np.nan)
 for (t,j),p in vals.items():
    if len(p)==1:x[t,ix[j]]=np.asarray(next(iter(p)))*.3048
 return x,dict(rows=n,keys=len(vals),conflicts=sum(len(v)>1 for v in vals.values()),tracks=len(ix))
def fragments(x,t,cond,seed):
 rng=np.random.default_rng(seed);first=x[t-5:t+1].transpose(1,0,2);last=x[t+20:t+26].transpose(1,0,2)
 def side(b,end):
    ix=np.flatnonzero(np.isfinite(b[:,[0,5]]).all((1,2)));ix=ix[rng.permutation(len(ix))]
    if end:mask=rng.random(len(ix))>=.2
    if end and cond!='C':ix=ix[mask]
    z=b[ix].copy();white=rng.normal(0,1,z.shape);bias=rng.normal(0,1,(len(ix),1,2));return ix,z+(.2*white if cond=='W' else .04*white+.2*bias if cond=='D' else 0)
 a,aa=side(first,False);b,bb=side(last,True);return a,aa,b,bb
def approx(z,start):
 z=np.asarray(z,float);assert z.ndim==3 and z.shape[1:]==(6,2)and np.isfinite(z[:,[0,-1]]).all()
 t=np.arange(6)/5;good=np.isfinite(z).all(2);den=good.sum(1);tm=(good*t).sum(1)/den;clean=np.where(good[:,:,None],z,0);ym=clean.sum(1)/den[:,None];dx=(t-tm[:,None])*good;v=(dx[:,:,None]*(clean-ym[:,None])).sum(1)/(dx**2).sum(1)[:,None];te=1 if start else 0;raw=z[:,5 if start else 0];pred=ym+(te-tm)[:,None]*v
 return {'B':(raw,z[:,5]-z[:,0]),'R':(raw,v),'F':(pred,v)}
def link(X,Y):
 x,v=X;y,w=Y;d=(cdist(x+4*v,y)+cdist(x,y-4*w))/2;n,m=d.shape;ans=np.full(n,-1,int)
 if n and m:
    ii,jj=linear_sum_assignment(np.hstack([d,np.full((n,n),12.)]))
    for i,j in zip(ii,jj):
       if j<m and d[i,j]<12:ans[i]=j
 return ans
def midpoint(X,Y,i,j):return (X[0][i]+Y[0][j])/2+.5*(X[1][i]-Y[1][j])
def summary(rows):
 groups={}
 for g in ('ALL','lankershim','i-80','us-101'):
    rr=[r for r in rows if r['site']==g or g=='ALL'];groups[g]={c:{a:{k:sum(r[c][a][k]for r in rr)for k in rr[0][c][a]}for a in ARM}for c in 'CWD'}
 def gain(g,c,a,b):
    f=lambda s:groups[g][c][s]['joint']/max(1,groups[g][c][s]['n']);return f(a)-f(b)
 w=groups['ALL']['W'];flags=[gain('ALL','W','F','B')>=.05,gain('ALL','W','OF','OB')>=.05,w['F']['wrong']<=w['B']['wrong'],all(gain(g,'C','F','B')>=-.01 for g in groups if g!='ALL'),gain('ALL','D','F','B')>=.03,gain('ALL','W','F','R')>=.02]
 return dict(groups=groups,criteria=flags)
