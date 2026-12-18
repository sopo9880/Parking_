"""Compute alternative polygon centroids by a fan of signed triangles; work in original pixels."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
def inside(z,p):
    if z is None:return True
    x,y,w,h=z;return x-1e-9<=p[0]<=x+w+1e-9 and y-1e-9<=p[1]<=y+h+1e-9
def poly(points):
    v=np.asarray(points,float).reshape(-1,2);origin=v[0];pts=v-origin
    cross=pts[:-1,0]*pts[1:,1]-pts[:-1,1]*pts[1:,0]
    area2=sum(cross)
    if abs(area2)<1.e-9:return None
    ctr=origin+np.sum((pts[:-1]+pts[1:])*cross[:,None],axis=0)/(3*area2)
    return ctr,min(40.,.45*np.sqrt(abs(area2)*.5))
def pair(cent,zone,annotations):
    accept=[i for i,v in enumerate(cent) if inside(zone,v)];sp=[]
    for a in annotations:
        g=poly(a['segmentation'][0])
        if g is not None and inside(zone,g[0]) and 0<=g[0][0]<1280 and 0<=g[0][1]<720:sp.append((*g,int(a['category_id'])))
    if not accept or not sp:return set(accept),{},sum(not v for _,_,v in sp)
    d=np.linalg.norm(np.asarray(cent)[accept,None,:]-np.array([p for p,_,_ in sp])[None,:,:],axis=2)
    good=d<=np.array([r for _,r,_ in sp])+1.e-9
    i,j=linear_sum_assignment(np.where(good,d/10,10*(1+min(d.shape))))
    match={accept[a]:sp[b][2] for a,b in zip(i,j) if good[a,b]}
    assert len(match)==(maximum_bipartite_matching(csr_matrix(good),perm_type='column')>=0).sum()
    return set(accept),match,sum(v==0 for _,_,v in sp)

