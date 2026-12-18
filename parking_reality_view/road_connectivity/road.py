import cv2
import numpy as np
def seed(road):
 h,w=road.shape;s=np.zeros_like(road,dtype=bool);s[90*h//100:98*h//100,35*w//100:65*w//100]=True;return s&road
def visible(road,bridge):
 r=np.asarray(road,bool);s=seed(r)
 if not s.any():return np.zeros_like(r)
 n,c=cv2.connectedComponents((r|bridge).astype('uint8'),connectivity=8)
 ids=np.unique(c[s]);assert 0 not in ids;return r&np.isin(c,ids)
def arms(raw):
 r=raw==6;v=np.isin(raw,(20,80,83,102));return dict(R=r,S=visible(r,np.zeros_like(r)),B=visible(r,v),I=visible(r,v[:,::-1]))
def confusion(p,g):
 valid=g!=11;truth=g==3
 return [int(np.sum(p&truth)),int(np.sum(p&valid&~truth)),int(np.sum(~p&truth))]
def jacc(x):
 a,b,c=x
 return a/(a+b+c) if a+b+c else None

