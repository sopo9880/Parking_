"""CFA01: all boxes in one frame, not box-average accuracy."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from collections import Counter,defaultdict
from itertools import combinations
from math import ceil

def arr(x):return np.array(x,float).reshape(-1,4)
def iou(a,b):
 a,b=arr(a),arr(b)
 intersect=(np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).clip(0).prod(2)
 den=(a[:,2:]-a[:,:2]).prod(1)[:,None]+(b[:,2:]-b[:,:2]).prod(1)[None,:]-intersect
 return np.divide(intersect,den,out=np.zeros_like(intersect),where=den>0)
def hits(sim,t):
 a,b=linear_sum_assignment(sim>=t,maximize=True)
 return int((sim[a,b]>=t).sum())
def augment(sim,t):
 edges=[list(map(int,x.nonzero()[0])) for x in sim>=t];owner={}
 def visit(u,seen):
  for v in edges[u]:
   if v in seen:continue
   seen.add(v)
   if v not in owner or visit(owner[v],seen):owner[v]=u;return True
  return False
 return sum(visit(u,set()) for u in range(len(edges)))
def probe(box):
 sizes=[len(box[k]) for k in 'YVH'];v=[]
 for a,b in combinations('YVH',2):
  m=iou(box[a],box[b]);den=len(box[a])+len(box[b]);v.append([2*hits(m,t)/den if den else 0. for t in (.5,.75)])
 eq=min(sizes)>0 and len(set(sizes))==1
 return dict(n=sizes[0],C=int(eq),F=int(eq and min(x[0] for x in v)==1),strength=[min(x[0] for x in v),sum(x[1] for x in v)/3,-(max(sizes)-min(sizes))])
def select(rows):
 by=defaultdict(list)
 for r in rows:by[r['group']].append(r)
 for gg in by.values():
  k=ceil(len(gg)*.20)
  for arm,key in [('G',lambda r:(*[-v for v in r['strength']],r['pixel'])),('B',lambda r:(r['n'],r['pixel'])),('R',lambda r:(r['pixel'],))]:
   ok={r['pixel'] for r in sorted(gg,key=key)[:k]}
   for r in gg:r[arm]=int(r['pixel'] in ok)
def metric(row):
 n=row['known']
 return {k:row[k]/n if n else None for k in ('count_exact','joint50','joint75')}
def summarize(groups):
 def pool(gs):
  out={}
  for arm in 'ACFGBR':
   x=Counter()
   for g in gs:x.update(groups[g][arm])
   out[arm]={**dict(x),**{'rate':metric(x)}}
  return out
 test=[g for g in groups if g not in ('cam1','cam4','cam7')]
 h=pool(test);a,f,g,b=h['A'],h['F'],h['G'],h['B']
 win=sum((u:=groups[x]['G'])['joint50']*groups[x]['B']['known']>groups[x]['B']['joint50']*u['known'] for x in test)
 gates={'F_coverage':f['known']>=.1*a['known'],'F_precision':f['known']>0 and f['joint50']>=.9*f['known'],'G_vs_B':g['rate']['joint50']-b['rate']['joint50']>=.05,'G_vs_A':g['rate']['joint50']-a['rate']['joint50']>=.10,'G_wins':win>=6,'F_each':all((q:=groups[x]['F'])['known']>0 and q['joint50']>=.85*q['known'] for x in test)}
 return dict(heldout=h,development=pool([g for g in groups if g not in test]),heldout_groups=test,group_wins=win,gates=gates)
