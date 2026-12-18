import numpy as np
from scipy.ndimage import distance_transform_edt
def distances(m):return distance_transform_edt(np.pad(m,1))[1:-1,1:-1]
def mix(r,s,m,mode):
    if mode not in ('H0','H1','F0','F1') or not np.any(m):raise ValueError('mode or mask')
    d=distances(m);ring=m&(d<=2)
    z=s.astype(float)
    if mode.endswith('1'):z=np.clip(z+np.median(r[ring].astype(float)-z[ring],axis=0),0,255)
    w=max(2,.2*min(m.shape));t=np.minimum(1,d/w)
    alpha=(m.astype(float) if mode[0]=='H' else t*t*(3-2*t))[:,:,None]
    out=np.rint(r*(1-alpha)+z*alpha).astype(np.uint8)
    return out,ring

