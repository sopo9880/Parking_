"""Three public illustrations generated solely from deterministic, invented points."""
import numpy as np
from motion import signs, METHODS
from sources import store, write


def scenes():
    t=np.arange(96)
    stop=np.r_[np.arange(49)*11, np.full(10,528), 528.-np.arange(37)*6.5]
    x=np.r_[np.linspace(120,480,32),480+116*np.sin(np.linspace(0,np.pi,32)),
            np.linspace(480,120,32)]
    y=np.r_[np.full(32,80),196-116*np.cos(np.linspace(0,np.pi,32)),np.full(32,312)]
    choices=[np.c_[stop+95,np.full(96,197)],np.c_[x,y],
             np.c_[np.linspace(95,630,96),np.full(96,197)]]
    result=[]
    for k,p in enumerate(choices):
        q=p/4
        labels=signs(t,q)[:,METHODS.index("M")].tolist()
        angle=np.zeros(len(t))
        if k==1:
            angle=np.arctan2(np.gradient(p[:,1]),np.gradient(p[:,0]))
        result.append(dict(xy=np.round(p,3).tolist(),theta=np.round(angle,5).tolist(),m=labels))
    return result


if __name__=="__main__":
    write(store()/"toy.json",scenes())
