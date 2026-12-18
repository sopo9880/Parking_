"""Only two arrays of anonymous 2-D centers enter estimate. Units: image pixel."""
import numpy as np
from scipy.spatial.distance import cdist
METH=('Z','M','V','G')
def mutual(a,b,d):
 z=cdist(a+d,b,'sqeuclidean');j=z.argmin(1);r=z.argmin(0);i=np.arange(len(a));keep=(r[j]==i);return i[keep],j[keep],z[i[keep],j[keep]]
def estimate(a,b):
 a,b=(np.array(v,float).reshape(-1,2) for v in (a,b));out=np.full((4,2),np.nan);out[0]=0
 if not len(a) or not len(b):return out
 i,j,e=mutual(a,b,np.zeros(2));m=np.median(b[j]-a[i],axis=0);out[1]=m
 delta=(b[None]-a[:,None]).reshape(-1,2);delta=delta[np.max(abs(delta),1)<=40]
 vals=[np.zeros(2),m]
 if len(delta):
    bins=np.floor(delta/2+.5).astype(int)+20;code=bins[:,1]*41+bins[:,0];cnt=np.bincount(code,minlength=1681);top=np.lexsort((np.arange(len(cnt)),-cnt))[:6]
    vals.extend(np.median(delta[code==h],axis=0) for h in top if cnt[h])
 best=None
 for k,d in enumerate(vals):
    i,j,e=mutual(a,b,d);w=e<=4;key=(int(w.sum()),-float(e[w].sum()),-k)
    if best is None or key>best[0]:best=(key,d,i[w],j[w])
 _,d,i,j=best
 if len(i):d=np.median(b[j]-a[i],axis=0)
 out[2]=d;i,j,e=mutual(a,b,d);i=i[e<=4]
 if len(i)>=max(6,.45*min(len(a),len(b))) and np.all(np.ptp(a[i],axis=0)>=20):out[3]=d
 return out
def injected(n,t,j):
 angle=(73*n+137*t)%360*np.pi/180
 return np.array([np.cos(angle),np.sin(angle)])*(2,12,32)[j%3]

