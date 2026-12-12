"""No field calibration labels. Reuse frozen 1603f74 operators and local arrays."""
from pathlib import Path
import sys, os, json
import cv2 as cv
import numpy as np

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'playbanana'))
from experiment import old, root, out as source, load, views, ground, unit, deg, compare
from surface import rays, shift, gradients
from geometry79 import basis
out=root/'ParkingBananaValidation'
out.mkdir(exist_ok=True)
yy,xx=np.indices((270,480))
methods=['raw','offset','affine','inverse','normal','joint']
def save(name,data):
    (out/name).write_text(json.dumps(data,indent=2,allow_nan=False,default=lambda v:v.item()))

def robust_plane(X,y):
    v=np.linalg.lstsq(X,y,rcond=None)[0]
    for _ in range(4):
        e=abs(X@v-y)
        w=np.minimum(1,1.5*np.median(e)/np.maximum(e,1e-7))
        v=np.linalg.lstsq(X*w[:,None],y*w,rcond=None)[0]
    return -unit(v),np.median(abs(X@v-y))/np.median(y)

def variants(z,n,K,mask,prior):
    X=rays(K)[mask]
    g=gradients(n,K)
    c,cz=shift(z,g)
    q=1/z
    b,bi=shift(q,-g)
    affine=(z+c)/np.median((z+c)[mask])
    inv=1/(q+b)
    N=n[mask].astype(float)
    N=np.where((N@prior<0)[:,None],-N,N)
    center=unit(np.median(N,axis=0))
    angular=np.linalg.norm(N-center,axis=1)
    w=np.minimum(1,1.5*np.median(angular)/np.maximum(angular,1e-7))
    normal=unit(np.average(N,axis=0,weights=w))
    result={}
    for name,d in zip(methods,[z,z+c,affine,inv]):
        u,res=robust_plane(X,1/d[mask])
        result[name]=(d,unit(prior+u),res)
    # Huber downweight outliers in the surface normal votes. Relative
    # reliabilities use within-plane dispersion and normal dispersion.
    raw_u,_=robust_plane(X,q[mask])
    inv_u,ri=robust_plane(X,(q+b)[mask])
    pools=[raw_u,inv_u,normal]
    dispersion=[result['raw'][2],ri,np.median(angular)]
    weights=1/np.maximum(dispersion,1e-6)
    u=normal
    for _ in range(4):
        distance=np.linalg.norm(np.array(pools)-u,axis=1)
        w=weights*np.minimum(1,np.median(distance)/np.maximum(distance,1e-7))
        u=unit(np.average(pools,axis=0,weights=w))
    result['normal']=(None,normal,None)
    result['joint']=(None,unit(prior+u),None)
    return result,dict(z_shift=c,q_shift=b,z_fit=cz,q_fit=bi,normal_spread=np.median(angular),
        prior_vs_normal_deg=deg(prior,normal),raw_vs_normal_deg=deg(raw_u,normal),
        offset_vs_normal_deg=deg(unit(2*(prior@result['offset'][1])*result['offset'][1]-prior),normal))

def depth_error(d,true,mask):
    fit=mask&(xx<240)
    test=mask&(xx>=240)
    s=np.median(true[fit]/d[fit])
    e=abs(s*d[test]-true[test])
    return dict(abs_rel=np.mean(e/true[test]),mae=e.mean(),valid=int(test.sum()))
