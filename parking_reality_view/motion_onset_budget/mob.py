import numpy as np
from collections import defaultdict
ARMS='RCJ';DEAD=[0,1,2,4]
def raster(pts):
 d=defaultdict(float)
 for x,y in np.asarray(pts,float).reshape(-1,2):
    if not np.isfinite(x) or not np.isfinite(y):continue
    a,b=x/3,y/3;i,j=int(np.floor(a)),int(np.floor(b));u,v=a-i,b-j
    for h,k,wt in ((0,0,(1-u)*(1-v)),(1,0,u*(1-v)),(0,1,(1-u)*v),(1,1,u*v)):d[i+h,j+k]+=wt
 return d
def cue(x):
 out=[];last=None;ema=0.
 for row in x:
    m=raster(row);v=sum(abs(m.get(k,0)-last.get(k,0))for k in m.keys()|last.keys()) if last is not None else 0.;out.append((v,max(0.,v-ema)));ema=.9*ema+.1*v;last=m
 return np.array(out)
def schedule(z,step,phase,start,arm):
 if arm not in ARMS or z.shape[1:]!=(3,2) or not 0<=phase<step:raise ValueError('invalid inputs')
 order=[(start+j)%3 for j in range(3)];last={j:-3+n for n,j in enumerate(order)};out=[]
 for n,t in enumerate(range(phase,len(z),step)):
    if arm=='R':j=order[n%3]
    else:
       age={j:n-last[j]for j in order}
       if max(age.values())>=4:j=max(order,key=lambda k:age[k])
       else:j=max(order,key=lambda k:(z[t,k,0 if arm=='C' else 1],age[k]))
    out.append(j);last[j]=n
 return out
def events(x):
 x=np.asarray(x,float);nt,nv=x.shape[:2];anchor=np.full((nv,2),np.nan);out=[]
 for t in range(10,nt-5):
    now=x[t];hist=x[t-10:t+1];ok=np.isfinite(hist).all((0,2));anchor[~np.isfinite(now).all(1)]=np.nan;st=ok&(np.max(np.sum((hist-now)**2,axis=2),axis=0)<=.35**2);anchor[st]=now[st]
    delta=np.sum((now-anchor)**2,axis=1);ix=np.flatnonzero(delta>=.8**2)
    if len(ix):
       f=x[t:t+6,ix];su=np.isfinite(f).all((0,2))&(np.max(np.sum((f-anchor[ix])**2,axis=2),axis=0)>=1.2**2)
       if t>=20:out.extend((t,int(c))for c in ix[su])
       anchor[ix]=np.nan
 return out
def independent_events(x):
 out=[]
 for j in range(x.shape[1]):
    a=x[:,j];windows=np.lib.stride_tricks.sliding_window_view(a,11,axis=0).transpose(0,2,1)
    stable=np.zeros(len(a),bool);stable[10:]=np.all(np.linalg.norm(windows-windows[:,-1:],axis=2)<=.35,axis=1);lock=None
    for t in range(10,len(a)-5):
       b=a[t]
       if not np.isfinite(b).all():lock=None;continue
       if stable[t]:lock=b;continue
       if lock is None or np.hypot(*(b-lock))<.8:continue
       d=np.linalg.norm(a[t:t+6]-lock,axis=1);lock=None
       if t>=20 and np.isfinite(d).all()and max(d)>=1.2:out.append((t,j))
 return sorted(out)
def summarize(z,events,nt,step,phase):
 from bisect import bisect_left
 obs=[[phase+k*step for k,v in enumerate(z)if v==j]for j in range(3)];assert all(obs)
 out=[]
 for j,(ts,qq) in enumerate(zip(events,obs)):
    gaps=np.diff([0]+qq+[nt-1]);hist=[0]*12
    for t,_ in ts:
       k=bisect_left(qq,t);delay=qq[k]-t if k<len(qq) else 11;hist[min(11,delay)]+=1
    # Independently count each deadline from every dense hit set.
    for b in DEAD:
       can=set(q-d for q in qq for d in range(b+1));assert sum(t in can for t,_ in ts)==sum(hist[:b+1])
    out.append(dict(hist=hist,reads=len(qq),maxgap=int(max(gaps))))
 return out

