import itertools,math
from collections import Counter,defaultdict
import numpy as np
DIRS=tuple((a,b)for a in(-1,0,1)for b in(-1,0,1)if a or b);ARMS='SLGTM'
def events(x,phase):
 # All time indices are restricted to one vehicle and contiguous known samples.
 out=[];waiting=0;known=np.isfinite(x).all(1);bounds=np.flatnonzero(np.diff(np.r_[False,known,False].astype(int)))
 for aa,bb in bounds.reshape(-1,2):
    z=np.floor((x[aa:bb]-phase)/6).astype(int);ii=np.r_[0,np.flatnonzero((z[1:]!=z[:-1]).any(1))+1,len(z)];path=[]
    def consume(p):
       nonlocal waiting
       if len(p)>=2:waiting+=1
       for j in range(1,len(p)-1):
          a,b,c=[np.array(u)for u in p[j-1:j+2]];out.append((tuple(int(e)for e in b),DIRS.index(tuple(b-a)),DIRS.index(tuple(c-b))))
    for a,b in zip(ii[:-1],ii[1:]):
       if b-a<3:continue
       v=tuple(z[a])
       if path and path[-1]==v:continue
       if path and max(abs(u-w)for u,w in zip(path[-1],v))>1:consume(path);path=[]
       path.append(v)
    consume(path)
 return out,waiting
def fitted(ev,shuffle=False):
 r=np.random.default_rng(170092);d=defaultdict(list)
 for cell,i,j in ev:d[cell].append((i,j))
 co=defaultdict(lambda:np.zeros(8,np.int64));li=defaultdict(lambda:np.zeros(8,np.int64));gi=defaultdict(lambda:np.zeros(8,np.int64))
 for cell,rows in sorted(d.items()):
    inc=[i for i,j in rows]
    if shuffle:r.shuffle(inc)
    for (_,j),i in zip(rows,inc,strict=True):li[cell][j]+=1;co[cell,i][j]+=1;gi[i][j]+=1
 return co,li,gi
def probs(f,fs,cell,i):
 co,li,gi=f;s=np.full(8,.35/7);s[i]=.65
 def smooth(values,p,w):
    v=np.asarray(values,float);return(v+w*p)/(v.sum()+w)
 g=smooth(gi[i],s,8);l=smooth(li[cell],np.ones(8)/8,8);t=smooth(co[cell,i],g,6);m=smooth(fs[0][cell,i],g,6)
 return dict(S=s,L=l,G=g,T=t,M=m)
def metrics(ev,f,fs):
 z=Counter(n=0,turns=0,seen_cell_in=0,unseen_turn_among_known=0,unseen_transition=0)
 for cell,i,j in ev:
    z['n']+=1;turn=i!=j;z['turns']+=int(turn);co=f[0][cell,i];z['seen_cell_in']+=int(co.sum()>0);z['unseen_turn_among_known']+=int(co.sum()>0 and co[j]==0);z['unseen_transition']+=int(co[j]==0)
    ps=probs(f,fs,cell,i)
    for a,y in ps.items():
       assert np.isclose(y.sum(),1)and min(y)>0;h=int(np.argmax(y)==j);loss=float(np.dot(y,y)-2*y[j]+1);check=float(np.sum((y-np.eye(8)[j])**2));assert abs(loss-check)<1e-12
       z[a+'_top']+=h;z[a+'_turntop']+=h*int(turn);z[a+'_brier_nano']+=round(loss*1e9)
 return dict(z)
def summarize(rows):
 totals={}
 for phase in ('0','3'):
    totals[phase]={}
    for pp in('all','AM','PM'):
       c=Counter()
       for z in rows:
          if pp=='all'or z['period']==pp:c.update(z[phase])
       totals[phase][pp]=dict(c)
 def rate(q,a):return q[a+'_brier_nano']/max(q['n'],1)/1e9
 x=totals['0']['all'];t=rate(x,'T');g=rate(x,'G');m=rate(x,'M');z=totals['3']['all']
 flags=[t<=.95*g,x['T_top']>=x['G_top']+.03*x['n'],x['T_turntop']>=x['S_turntop']+.10*x['turns'],t<=.98*m,rate(z,'T')<rate(z,'G')and all(rate(totals['0'][k],'T')<rate(totals['0'][k],'G')for k in('AM','PM')),x['unseen_turn_among_known']<=.05*x['seen_cell_in']]
 rng=np.random.default_rng(92064);pairs={p:[v['0']for v in rows if v['period']==p]for p in('AM','PM')};delta=[]
 for _ in range(10000):
    ss=[v[i]for vv in ('AM','PM') for v in [pairs[vv]] for i in rng.integers(0,len(v),len(v))];n=sum(x['n']for x in ss);diff=sum(x['G_brier_nano']-x['T_brier_nano']for x in ss)/max(n,1)/1e9;delta.append(diff)
 return dict(totals=totals,criteria=flags,clip_interval_for_G_minus_T=[float(s)for s in np.quantile(delta,[.025,.975])])

