"""Causal polarity selection for unsigned world-plane axes; track IDs assumed correct."""
import numpy as np
from math import pi,atan2,cos,sin
from collections import Counter
def observations(x,ax,seed,stress):
 rng=np.random.default_rng(seed);place=x+rng.normal(0,.10 if stress else .03,x.shape);a=(ax+rng.normal(0,(16 if stress else 6)*pi/180,ax.shape))%pi
 if stress:a[rng.random(a.shape)<.20]=np.nan
 return place,a

def lift(a):
 # Lift one connected axial path into a continuous oriented basis (still unknown up to global sign).
 v=np.array(a,float,copy=True);ok=np.isfinite(a);v[ok]=np.unwrap(a[ok]*2)/2;return v
def decide(x,a):
 n=len(x);out=np.full((n,3),np.nan);theta=lift(a);score=0.;first=prev=0
 # When a measured axis is missing we never publish a heading, even if earlier memory exists.
 for t,r in enumerate(theta):
  if not np.isfinite(r):continue
  event=0.
  if t>=2:
   d=x[t]-x[t-2];speed=np.linalg.norm(d) # metres per one second
   if speed>=.4:
    dot=(d[0]*np.cos(r)+d[1]*np.sin(r))/speed
    if abs(dot)>=.6:event=float(dot)
  if event:
   prev=1 if event>0 else -1
   if not first:first=prev
  score=.92*score+event
  for j,side in enumerate((prev,first,1 if score>=1.5 else -1 if score<=-1.5 else 0)):
   if side:out[t,j]=(r+(pi if side<0 else 0))%(2*pi)
 return out
def reference(x,a):
 # Independent scalar recursion lifts by inner products of adjacent oriented basis vectors.
 out=np.full((len(x),3),np.nan);bx=by=None;score=0.;first=prev=0
 for t,r in enumerate(a):
  if not np.isfinite(r):continue
  u,v=cos(r),sin(r)
  if bx is not None and bx*u+by*v<0:u,v=-u,-v
  bx,by=u,v;ev=0
  if t>=2:
   dx,dy=x[t]-x[t-2];norm=(dx*dx+dy*dy)**.5
   if norm>=.4 and abs(dx*u+dy*v)>=.6*norm:ev=(dx*u+dy*v)/norm
  if ev:
   prev=1 if ev>0 else -1;first=first or prev
  score=score*.92+ev
  for j,sg in enumerate((prev,first,(1 if score>=1.5 else -1 if score<=-1.5 else 0))):
   if sg:out[t,j]=atan2(v*sg,u*sg)%(2*pi)
 return out
def chunks(p):
 ids=np.flatnonzero(p);return np.split(ids,np.flatnonzero(np.diff(ids)!=1)+1) if len(ids) else []
def summary(rows):
 def pool(mode,subset,arm):
  z=Counter()
  for r in rows:z.update(r[mode][subset][arm])
  z=dict(z);z['rate_all']=z['hit']/z['total'] if z['total']else None;z['answered_accuracy']=z['hit']/z['ans']if z['ans']else None;return z
 all={k:{s:{a:pool(k,s,a) for a in 'TIM'}for s in ('all','forward','reverse','still','other','first_reverse')} for k in ('base','stress')}
 def rate(m,s,a):return all[m][s][a]['rate_all']
 def coverage(m,a):return all[m]['all'][a]['ans']/all[m]['all'][a]['total']
 gates={'reverse_gain_base':rate('base','reverse','M')-rate('base','reverse','T')>=.20,'all_vs_initial':rate('base','all','M')>=rate('base','all','I'),'still_vs_T':rate('base','still','M')>=rate('base','still','T')-.02,'coverage':coverage('base','M')>=.75,'stress_reverse':rate('stress','reverse','M')-rate('stress','reverse','T')>=.10,'bad_start':rate('base','first_reverse','M')>=.65}
 return dict(pool=all,gates=gates)
