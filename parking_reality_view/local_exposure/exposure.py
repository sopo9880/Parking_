import numpy as np
def expand(a):
 q=np.asarray(a);c=(q[:,:2]+q[:,2:])/2;d=q[:,2:]-q[:,:2];return np.c_[c-d,c+d]
def ring(t):
 mask=np.ones((128,128),bool);mask[32:96,32:96]=False;return np.median(t[:,mask],axis=1)
def gains(a,b):return np.clip(np.sqrt((np.asarray(b)+8.)/(np.asarray(a)+8.)),.67,1.5)
def change(a,b,g):
 v=g[:,None,None,:];return np.clip(np.rint(a*v),0,255).astype('uint8'),np.clip(np.rint(b/v),0,255).astype('uint8')
def pred(scores):
 d=scores[1]-scores[0];e=d-np.median(d);return (e>=.5).astype(int)-(e<=-.5).astype(int)

