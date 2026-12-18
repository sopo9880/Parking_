"""A scalar image-space envelope; no dataset or model dependencies."""
import math
def residual(p,g):
 x,y,r,b=map(float,p);w,h=r-x,b-y
 assert w>0 and h>0
 return max(0.,(x-g[0])/w,(y-g[1])/h,(g[2]-r)/w,(g[3]-b)/h)
def quantile(a):
 n=len(a);rank=(9*(n+1)+9)//10
 if rank>n:raise ValueError('too few calibration matches for finite bound')
 return float(sorted(a)[rank-1]),rank
def envelope(p,q,size):
 x,y,r,b=p;w,h=r-x,b-y
 assert q>=0 and w>0 and h>0
 return (max(0.,x-q*w),max(0.,y-q*h),min(size[0],r+q*w),min(size[1],b+q*h))
def within(e,g,t=1e-8):
 return e[0]<=g[0]+t and e[1]<=g[1]+t and e[2]>=g[2]-t and e[3]>=g[3]-t
def point(e,c):return e[0]<=c[0]<=e[2] and e[1]<=c[1]<=e[3]
def area(e):return max(0.,e[2]-e[0])*max(0.,e[3]-e[1])
def safe(a,b):return a/b if b else None
def calc(d):
 groups=d['groups'];keys=list(next(iter(groups.values())))
 total={k:sum(t[k] for t in groups.values()) for k in keys}
 def metrics(t):
    return {a:dict(coverage=safe(t[a+'_in'],t['matched']),reach=safe(t[a+'_in'],t['gt']),area=safe(t[a+'_area'],t['matched']),neighbor=safe(t[a+'_other'],t['matched'])) for a in 'OFC'}
 allm=metrics(total);m={g:metrics(t) for g,t in groups.items()};c=allm['C'];f=allm['F'];z=allm['O'];v=[.88<=c['coverage']<=.94,all(t['C']['coverage'] is not None and t['C']['coverage']>=.85 for t in m.values()),c['area']<=1.5,c['neighbor']-z['neighbor']<=.03,c['reach']-z['reach']>=.10,c['coverage']>=f['coverage'] and c['area']<=f['area']]
 return dict(total=total,metrics=allm,by=m,criteria=v)
