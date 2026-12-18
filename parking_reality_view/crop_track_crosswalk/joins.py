from collections import defaultdict,Counter
import numpy as np
ARMS='NTSV'
def makeindex(raw):
 out=defaultdict(list)
 for c,g,t,x,y,w,h in raw:
  if w<=0 or h<=0:continue
  u=max(0,min(3840,x+w)-max(0,x));v=max(0,min(2160,y+h)-max(0,y))
  if u and v:out[int(c),int(t)].append((int(g),u,v))
 return out
def options(idx,c,t,w,h):
 rows=[r for off in (-1,0,1)for r in idx.get((c,t+off),())];return {g for g,a,b in rows},{g for g,a,b in rows if abs(a-w)<=2 and abs(b-h)<=2}
def unique_inter(sets):
 if not sets:return None
 s=set.intersection(*sets);return next(iter(s))if len(s)==1 else None
def voting(sets):
 cnt=Counter(k for s in sets for k in s);r=cnt.most_common(2)
 if not r or r[0][1]<2 or r[0][1]*4<len(sets)*3 or len(r)>1 and r[0][1]==r[1][1]:return None
 return r[0][0]
def infer(rows,idx):
 # rows: anonymized source selection type; only other-camera rows for same benchmark label provided to inference
 by=defaultdict(list);choices={}
 for g,c,t,w,h in rows:by[g].append((c,t,w,h))
 for g,all in sorted(by.items()):
  for c in sorted({z[0] for z in all}):
   train=[options(idx,*z)for z in all if z[0]!=c];T=[z[0] for z in train];S=[z[1]for z in train]
   choices[g,c]={'N':g,'T':unique_inter(T),'S':unique_inter(S),'V':voting(S)}
 return choices
def aggregate(rows,cons):
 out={}
 for a in ARMS:
  x=Counter()
  for v in rows.values():x.update(v[a])
  q=dict(x);q['coverage']=q['ans']/q['n'];q['supported']=q['shape']/q['ans']if q['ans']else None;out[a]=q
 v,t=out['V'],out['T'];n=v['n'];flags={'coverage':v['coverage']>=.25,'shape95':bool(v['ans']and v['shape']>=.95*v['ans']),'each70':all((r:=z['V'])['ans']>0 and r['shape']>=.70*r['ans']for z in rows.values()),'vs_time':v['shape']-t['shape']>=.10*n,'shift':v['shape']>0 and v['shifted']<=.25*v['shape'],'no_conflict':v['ans']>0 and cons['V']['conflicting_source']+cons['V']['colliding_target']==0}
 return dict(total=out,gates=flags)
