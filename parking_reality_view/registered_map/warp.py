"""Transforms use 640x360 resized pixel centers; convert to/from 128x72 grid centers."""
import numpy as np,cv2
E=np.asarray([[1.,0,0],[0,1.,0]])
ANCHOR=np.array([(640*x,360*y) for x in (.2,.5,.8) for y in (.2,.5,.8)])
def apply(m,p):
    a=np.asarray(p,float).reshape(-1,2);return a@m[:,:2].T+m[:,2]
def comp(a,b):return (np.vstack([b,[0,0,1]])@np.vstack([a,[0,0,1]]))[:2]
def invert(m):return np.linalg.inv(np.vstack([m,[0,0,1]]))[:2]
def togrid(m,p):return (apply(m,(np.asarray(p,float).reshape(-1,2)+.5)*5-.5)+.5)/5-.5
def same(a,b,r=2):return a is not None and b is not None and np.max(np.linalg.norm(apply(a,ANCHOR)-apply(b,ANCHOR),axis=1))<=r
def planted(j):
    s=1 if j%2==0 else -1
    m=cv2.getRotationMatrix2D((319.5,179.5),s*2,1.);m[:,2]+=[s*25.6,-s*7.2];return m
def views(g,j):
    z=g.copy();z[:180,:320]=g[180:,320:];z[180:,320:]=g[:180,:320]
    return dict(raw=g,shift=cv2.warpAffine(g,planted(j),(640,360),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT),broken=z)

