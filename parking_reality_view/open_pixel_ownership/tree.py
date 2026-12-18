from collections import Counter
import numpy as np
def integral(p):return np.pad(np.asarray(p,dtype=np.int32).cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32),((1,0),(1,0)))
def density(q,ox,oy,x,y,rad):
 h,w=q.shape[0]-1,q.shape[1]-1;x=x-ox;y=y-oy;a=np.clip(x-rad,0,w);b=np.clip(y-rad,0,h);c=np.clip(x+rad+1,0,w);d=np.clip(y+rad+1,0,h);return (q[d,c]-q[b,c]-q[d,a]+q[b,a])/float((2*rad+1)**2)
def single(a,p,inte,x,y):
 w,h=a[2:]-a[:2];u=(x+.5-a[0])/w;v=(y+.5-a[1])/h;bit=density(inte,p.x,p.y,x,y,0)
 return np.stack([u,v,bit,*[density(inte,p.x,p.y,x,y,max(1,round(s*min(w,h))))for s in(.03,.09)]],axis=1).astype(np.float32)
def swap(x):return np.hstack([x[:,5:],x[:,:5]])
def swap_y(y):return np.array([1,0,2],np.uint8)[y]
def fit(x,y,features):
 def rec(ids,depth):
  cnt=np.bincount(y[ids],minlength=3);n=len(ids);best=None;gain=0.
  if depth<5 and n>=128 and np.count_nonzero(cnt)>1:
   parent=float(cnt@cnt)/n
   for f in features:
    for cut in (.125,.375,.5,.625,.875):
     isleft=x[ids,f]<=cut;size=int(isleft.sum())
     if min(size,n-size)<64:continue
     l=np.bincount(y[ids[isleft]],minlength=3);r=cnt-l;delta=(l@l)/size+(r@r)/(n-size)-parent
     if delta>gain+1e-10:gain=delta;best=(f,cut,isleft)
  if best is None:return {'p':(cnt/n).tolist()}
  f,cut,L=best;return {'f':f,'cut':cut,'l':rec(ids[L],depth+1),'r':rec(ids[~L],depth+1)}
 return rec(np.arange(len(y)),0)
def posterior(t,x):
 v=np.empty((len(x),3))
 def node(z,ids):
  if not len(ids):return
  if 'p'in z:v[ids]=z['p'];return
  left=x[ids,z['f']]<=z['cut'];node(z['l'],ids[left]);node(z['r'],ids[~left])
 node(t,np.arange(len(x)));return v
def pred(t,x):
 v=posterior(t,x)+posterior(t,swap(x))[:,[1,0,2]];a=v.argmax(1);a[(v[:,2]>=v.max(1))|(v[:,0]==v[:,1])]=2;return a.astype(np.uint8)
def measures(t):
 n=int(t.sum());own=int(t[:2].sum());none=int(t[2].sum());return dict(n=n,own=own,none=none,correct=int(np.trace(t)),correct_owner=int(t[0,0]+t[1,1]),false_owner=int(t[2,:2].sum()),assign=int(t[:,:2].sum()))
def aggregate(records):
 out={};flow=Counter();pairs=Counter()
 for g,z in records.items():
  flow.update(z['flow']);pairs.update(z['paired']);out[g]={k:measures(np.array(v))for k,v in z['tables'].items()}
 keys='NMBS';tot={a:dict(sum((Counter(w[a])for w in out.values()),Counter()))for a in keys};tot={a:{k:tot[a].get(k,0)for k in ('n','own','none','correct','correct_owner','false_owner','assign')}for a in keys};M,S,B=[tot[k]for k in 'MSB'];macro={k:sum(z[k]['correct']/z[k]['n']for z in out.values()if z[k]['n'])/sum(z[k]['n']>0 for z in out.values())for k in keys};gates=[4*S['false_owner']<=3*M['false_owner'],100*S['correct_owner']>=97*M['correct_owner'],100*(S['correct']-M['correct'])>=2*M['n'],sum(z['S']['correct']>z['M']['correct']for z in out.values())>=6,100*S['correct_owner']>=95*S['assign']and S['assign']>0,macro['S']>macro['B']]
 return dict(totals=tot,macro=macro,gates=gates,paired=dict(pairs),flow=dict(flow))

