import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
def peak(rows):
 counts={}
 for _id,c,s,e in rows:
    assert s<=e;counts[s]=counts.get(s,0)+1;counts[e+1]=counts.get(e+1,0)-1
 a=m=0
 for t,n in sorted(counts.items()):a+=n;m=max(m,a)
 return m
def narrow(rows,top):
 n=len(rows);B=max((peak([r for r in rows if r[1]==c])for c in set(r[1]for r in rows)),default=0);G={m:set()for m in 'TFP'}
 for i,(tok,c,s,e)in enumerate(rows):
    for j,(tok2,cam,st,en)in enumerate(rows):
       gap=st-e
       if gap<=0:continue
       G['T'].add((i,j))
       if gap<=180:G['F'].add((i,j))
       if(c==cam and gap<=30)or(c!=cam and gap<=1350 and tok in top.get(tok2,[])):G['P'].add((i,j))
 out={'B':B}
 for k,z in G.items():
    if z:
       a,b=zip(*z);g=csr_matrix((np.ones(len(a),dtype=np.int8),(a,b)),shape=(n,n));m=(maximum_bipartite_matching(g,perm_type='column')>=0).sum()
    else:m=0
    out[k]=int(n-m)
 assert out['T']==peak(rows)and out['B']<=out['T']<=min(out['F'],out['P']);return out,G
def true_edges(rows,ids):
 gr={}
 for i,(t,c,s,e)in enumerate(rows):gr.setdefault(ids[t],[]).append((s,e,i))
 return {(a[2],b[2])for seq in gr.values()for a,b in zip(sorted(seq),sorted(seq)[1:])}
def altmatching(n,z):
 adj=[[]for _ in range(n)]
 for i,j in sorted(z):adj[i].append(j)
 owner={}
 def aug(i,seen):
    for j in adj[i]:
       if j in seen:continue
       seen.add(j)
       if j not in owner or aug(owner[j],seen):owner[j]=i;return True
    return False
 return sum(aug(i,set())for i in range(n))
def summarize(rows):
 out={}
 for sec in (30,60):
    rr=[r for r in rows if r['seconds']==sec];t={}
    for arm in 'BTFP':
       widths=[r['n']-r['lower'][arm]for r in rr];t[arm]=dict(windows=len(rr),covered=sum(r['lower'][arm]<=r['unique']<=r['n']for r in rr),sum_width=sum(widths),mean_width=sum(widths)/len(widths),max_width=max(widths),min_slack=min(r['unique']-r['lower'][arm]for r in rr),feasible=None if arm=='B'else sum(r['excluded'][arm]==0 for r in rr))
    out[str(sec)]=t
 z=out['60'];p=z['P'];flags=[p['covered']==p['windows'],p['mean_width']<=.75*z['B']['mean_width'],p['mean_width']<=10,p['feasible']==p['windows'],out['30']['P']['covered']==out['30']['P']['windows'],p['mean_width']<=.9*z['F']['mean_width']];return dict(slices=out,criteria=flags)
