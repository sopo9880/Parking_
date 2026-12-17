"""Designed inputs in an invented plane. No recorded traffic or ground truth needed."""
import numpy as np
from config_tr import OUT,write
from phase import compare,decisions
from witness import Candidate


def straight(t,y=0.):
    t=np.asarray(t,dtype=int)
    zero=np.zeros(len(t))
    return np.c_[t,(t-t[0])*.90,zero+y,zero+.90,zero,zero]


def delay(x,n):
    z=x.copy()
    z[:,0]+=n
    return z


def scene(choice,lag=2):
    c=Candidate(np.eye(3),36,35.,0.)
    a=straight(np.arange(40,130))
    b=delay(a,lag)
    x=straight(np.arange(40,68),y=3.)
    y=delay(x,lag)
    if choice=='jump':
        y=delay(y,6)
    elif choice=='silent':
        y=y[:0]
    elif choice=='sparse':
        x=straight(np.arange(31,51,2),y=3.)
        y=delay(x,lag)
    elif choice=='echo':
        y=np.concatenate([delay(y,i*35) for i in range(9)])
        y[:,-1]=np.repeat(np.arange(9),len(x))
    elif choice!='steady':
        raise ValueError(choice)
    return c,a,b,x,y


def examples():
    result={}
    for mode in ('steady','jump','silent','sparse','echo'):
        w,p,h,r=compare(*scene(mode))
        result[mode]=dict(first=w.lag,pooled=p.lag,second=h.lag,peaks=r.remote,
                          votes=r.hits,weight=r.mass,rival=r.rival,
                          verdicts=list(map(int,decisions(w,p,h,r))))
    return result


if __name__=='__main__':
    write(OUT/'demo.json',examples())
