"""Anonymous screen-relative size descriptors; no visual ID or cross-camera ID in scoring rules."""
from itertools import combinations
import numpy as np
from collections import defaultdict,Counter
ARMS='TRGSJ'
def fragments(raw):
 by=defaultdict(list)
 for c,g,t,x,y,w,h in raw:
  if w>0 and h>0:by[int(c),int(g)].append((int(t),x,y,w,h))
 out=[];bad=0
 for (c,g),v in by.items():
  v=sorted(set(v));cuts=[0]+[j for j in range(1,len(v))if v[j][0]-v[j-1][0]>15]+[len(v)]
  for l,r in zip(cuts,cuts[1:]):
   a=np.array(v[l:r]);t=a[:,0]
   if t[-1]-t[0]<12:continue
   if len(set(t))<len(t):bad+=1;continue
   ends=[]
   for m in ((t<=t[0]+6),(t>=t[-1]-6)):
    u=a[m];x,y,w,h=u[:,1:].T;ends.append([float(v) for v in np.median(np.stack(((x+w/2)/3840,(y+h)/2160,.5*np.log(w*h),np.log(w/h)),axis=1),axis=0)])
   out.append((c,(t[0]-1)/15,(t[-1]-1)/15,*ends,g))
 out.sort(key=lambda a:a[:-1]);assert len(out)==len({(c,t,e,tuple(p),tuple(q))for c,t,e,p,q,g in out})
 return [(i,*r[:-1])for i,r in enumerate(out)],{i:r[-1]for i,r in enumerate(out)},bad
def fit(rows):
 m=defaultdict(list)
 for i,c,s,e,p,q in rows:
  if 0<=s<=e<195:
   for side,z in enumerate((p,q)):m[c,side].append(z)
 return {k:np.array(v,float)for k,v in m.items()}
def quant(v,ref):
 return ((ref<v).sum(0)+.5*(ref==v).sum(0))/len(ref)
def describe(z,ref):
 z=np.array(z);dd=np.sum((ref[:,:2]-z[:2])**2,axis=1);idx=np.argsort(dd,kind='stable')[:32]
 return np.r_[z[2:],quant(z[2:],ref[:,2:]),quant(z[2:],ref[idx,2:])]
def sort_options(cur,options):
 if not options:return {a:[]for a in ARMS}
 ix=np.array([o[0]for o in options]);dt=np.array([o[1]for o in options]);fe=np.array([o[2]for o in options]);a=np.abs(fe-cur);raw=a[:,0]+.5*a[:,1];glob=a[:,2]+.5*a[:,3];sp=a[:,4]+.5*a[:,5]
 def rank(d):return np.lexsort((ix,dt,d))
 t,s=rank(dt),rank(sp);joint=np.argsort(t)+np.argsort(s)
 return {k:ix[rank(d)].tolist()for k,d in zip(ARMS,(dt,raw,glob,sp,joint))}
def sets(rows):
 m=fit(rows);assert all(len(v)>=32 for v in m.values())and len(m)==8;outs=[(i,c,e,describe(q,m[c,1]))for i,c,s,e,p,q in rows if 210<=e<420]
 ins=[(i,c,s,describe(p,m[c,0]))for i,c,s,e,p,q in rows if 300<=s<420]
 z={}
 for tri in combinations((1,2,3,4),3):
  cases=[]
  for i,c,s,v in ins:
   if c not in tri:continue
   options=[(j,s-e,u)for j,b,e,u in outs if b in tri and b!=c and 0<s-e<=90]
   cases.append((i,sort_options(v,options)))
  z[''.join(map(str,tri))]=cases
 return z,{str(k):len(v)for k,v in sorted(m.items())}
def summarize(rows):
 total={}
 for a in ARMS:
  q=Counter();h=Counter()
  for z in rows.values():
   q.update({k:v for k,v in z[a].items()if k!='hist'});h.update(z[a]['hist'])
  ranks=[int(k)for k,n in h.items()for _ in range(n)];q=dict(q);q['median']=float(np.median(ranks)) if ranks else None;total[a]=q
 s,g,r,t,j=(total[a]for a in 'SGRTJ');n=s['positive'];assert n>0
 gates={'local_global_top5':s['top5']-g['top5']>=.05*n,'local_raw_top5':s['top5']-r['top5']>=.05*n,'local_median':s['median']<=.8*t['median'],'joint_top5':j['top5']-t['top5']>=.10*n,'joint_precision':j['top1']>=.5*j['answers'],'wins':sum(v['S']['top5']>v['G']['top5']for v in rows.values())>=3}
 return dict(total=total,gates=gates)
