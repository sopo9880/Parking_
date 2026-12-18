from itertools import permutations
from collections import Counter
import numpy as np
ARMS='AMTUP'
def decisions(pool,top,margin,a,b,c):
 out=[]
 for x in pool[a]:
  y=top[x,b];z=top[x,c];m=top[y,a]==x;t=m and z==top[y,c];u=t and top[z,a]==x and top[z,b]==y
  out.append([x,y,z,{'A':True,'M':m,'T':t,'U':u,'P':False},min(margin[x,b],margin[y,a])])
 k=sum(r[3]['U']for r in out);matched=sorted((r for r in out if r[3]['M']),key=lambda r:(-r[4],r[0]))[:k]
 for r in matched:r[3]['P']=True
 return out
def aggregate(rows):
 out={}
 for a in ARMS:
  d=Counter()
  for r in rows.values():d.update(r[a])
  r=dict(d);r['precision']=r['hit']/r['answered']if r['answered']else None;r['coverage']=r['answered']/r['n'];out[a]=r
 m,u,p=(out[x]for x in 'MUP');n=u['answered'];flags={'precision':bool(n and u['hit']>=.8*n),'vs_mutual':bool(n and u['precision']-m['precision']>=.10),'keeps_hits':u['hit']>=.50*m['hit'] and m['hit']>0,'coverage':u['coverage']>=.05,'vs_equal_budget':bool(n and u['hit']-p['hit']>=.03*n),'witness_true':bool(u['hit']and u['triple_hit']>=.80*u['hit'])}
 return dict(total=out,gates=flags)
