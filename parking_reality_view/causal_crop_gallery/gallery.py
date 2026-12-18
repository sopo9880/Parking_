import numpy as np
from collections import Counter,defaultdict
WINDOWS=(12,45,90,180,600);ARMS='TCJ'
def recent(rows,c,t,window):
 # rows are (opaque sample key, camera-local token, camera, frame). No inter-camera identity.
 state={}
 for k,local,cam,f in rows:
  if cam==c and 0<t-f<=window*15 and (local not in state or (f,k)>state[local]):state[local]=(f,k)
 return [v[1]for v in sorted(state.values())]
def rank(q,rr,vec,frames):
 if not rr:return {a:[]for a in ARMS}
 ids=np.asarray(rr);d=np.asarray([frames[q]-frames[k] for k in rr]);sim=np.asarray([np.dot(vec[q],vec[k])for k in rr]);a=np.lexsort((ids,d));b=np.lexsort((ids,-sim));j=np.lexsort((ids,d,np.argsort(a)+np.argsort(b)))
 return {k:ids[v].tolist()for k,v in zip(ARMS,(a,b,j))}
def aggregate(rows):
 totals={}
 for w in WINDOWS:
  k=str(w);out={}
  for a in ARMS:
   x=Counter()
   for r in rows.values():x.update(r[k][a])
   q=dict(x);q['precision']=q['top1']/q['ans']if q['ans']else None;q['recall5']=q['top5']/q['prior']if q['prior']else None;out[a]=q
  totals[k]=out
 c,t,j=(totals['90'][x]for x in 'CTJ');inf=totals['600']['C'];f={'precision':bool(c['ans']and c['top1']>=.6*c['ans']),'rec5':bool(c['prior']and c['top5']>=.5*c['prior']),'vs_recency':bool(c['prior']and c['top1']-t['top1']>=.20*c['prior']),'retains_prior':bool(inf['prior']and c['prior']>=.80*inf['prior']),'gallery_coverage':c['ans']>=.6*c['n'],'wins':sum(r['90']['C']['top1']>r['90']['T']['top1']for r in rows.values())>=8}
 return dict(total=totals,gates=f)
