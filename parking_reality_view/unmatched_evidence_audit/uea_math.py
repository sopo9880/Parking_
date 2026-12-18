from collections import deque
def maxcard(rows):
 m={}
 def aug(u,visited):
    for v in rows[u]:
       if v in visited:continue
       visited.add(v)
       if v not in m or aug(m[v],visited):m[v]=u;return True
    return False
 return sum(aug(u,set())for u in range(len(rows)))
def wrap(x,l,w):return l+(x-l+.5*w)%w
def calc(groups):
 total={k:sum(t[k]for t in groups.values())for k in next(iter(groups.values()))}
 n=total['N'];k=total['budget'];f=total['FN'];t=total['TN'];expect=sum(v['budget']*v['N']/v['pred'] for v in groups.values() if v['pred']);eligible=[r for r in groups.values() if r['N']>=5]
 flags=[n>=30,bool(n) and f/n>=.35,bool(k)and f/k>=.08,f>=t+10,bool(eligible) and sum(r['FN']>=r['TN'] for r in eligible)>=.75*len(eligible),expect>0 and f>=1.5*expect]
 return dict(total=total,expected=expect,eligible=len(eligible),criteria=flags)
