"""Separate brute-force decision & clock interval oracle for fixed query subsample."""
from itertools import product
def oracle(fr,pr,now,m):
    groups=[]
    for c in range(3):
        ff=[f for f in fr if f[1]==c and now-300<f[0]<=now]
        pp=[p for p in pr if p[1]==c and p[0]<=now and p[2]>=now-200]
        pnew=max(pp,key=lambda z:(z[2],z[0])) if pp else None
        ans=[]
        for a,_,st,k,key in ff:
            if m=='R':low=high=0
            elif m=='P':low=high=max(f[2]-f[0] for f in ff)
            elif m=='M':
                if pnew is None:continue
                r,_,s,cv,_=pnew;low=high=cv-(s+r)/2
            else:
                # Explicit all bracket-pair hulls instead of factored extrema.
                hulls=[(min(p[3]-p[0],q[3]-q[0]),max(p[3]-p[2],q[3]-q[2])) for p in pp for q in pp if p[4]<k<q[4]]
                if not hulls:continue
                low=max(z[0] for z in hulls);high=min(z[1] for z in hulls)
                if low>high:continue
            l,u=st-high,st-low
            if now-80<=l<=u<=now:ans.append((l,u,key))
        groups.append(ans)
    best=None;answer=None
    for v in product(*groups):
        floor=min(x[0] for x in v);ceiling=max(x[1] for x in v)
        if ceiling-floor>10:continue
        rank=(floor,-ceiling,tuple((x[0],-x[1],x[2]) for x in v))
        if best is None or rank>best:best=rank;answer=tuple(x[2] for x in v)
    return answer
