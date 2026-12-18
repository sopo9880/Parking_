"""Anchors and annotated cars are in original pixel space, boxes in opposite corners."""
import cv2
import numpy as np
def inside_xy(point,zone):
    return zone is None or zone[0]<=point[0]<=zone[0]+zone[2] and zone[1]<=point[1]<=zone[1]+zone[3]
def strong_edges(B,anns,zone):
    c=(B[:,:2]+B[:,2:])*.5;inside=np.array([inside_xy(x,zone) for x in c],bool)
    a=np.asarray([x['bbox'] for x in anns],float).reshape(-1,4);a[:,2:]+=a[:,:2]
    sz=np.maximum(0,np.minimum(B[:,None,2:],a[None,:,2:])-np.maximum(B[:,None,:2],a[None,:,:2]))
    inter=np.prod(sz,axis=2);union=np.prod(B[:,2:]-B[:,:2],axis=1)[:,None]+np.prod(a[:,2:]-a[:,:2],axis=1)[None,:]-inter
    basic=(2*inter>=union)&(union>0)&inside[:,None]
    E=np.zeros_like(basic)
    for i,j in zip(*np.where(basic)):
        E[i,j]=any(cv2.pointPolygonTest(np.array(k,np.float32).reshape(-1,2),tuple(c[i]),False)>=0 for k in anns[j]['segmentation'] if len(k)>=6)
    hits=(E&(E.sum(1)==1)[:,None]&(E.sum(0)==1)[None,:]).any(1)
    return np.stack([inside,basic.any(1),E.any(1),hits],axis=1)

