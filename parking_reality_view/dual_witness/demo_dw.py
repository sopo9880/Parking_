"""Self-contained analytic demonstration. No frame or source-record dependency."""
import numpy as np
from config_dw import OUT, write
from witness import propose, Anchor, clock, warp


def example():
    # Synthetic four rows with distinct staggering; only shape and time enter the solver.
    x=np.array([[c*4+(row%2)*1.55+(c*3+row*5)%7*.09,
                 row*6+(row//2)*5+((c+c*c+row)%5)*.14]
                for row in range(4) for c in range(11) if (c+row*3)%5!=2])
    rotation=np.array([[-1.,0.,40],[0.,-1.,25.],[0.,0.,1.]])
    left=Anchor(np.eye(3),x)
    right=Anchor(np.eye(3),warp(rotation,x)[::-1])
    match=propose(left,right)
    if match is None:
        raise ValueError('demo missing match')
    t=np.arange(40)
    A=np.c_[t,.9*t+2,np.full(40,12),np.full(40,.9),t*0,t*0]
    B=np.c_[t+5,warp(rotation,A[:,1:3]),np.full(40,-.9),np.zeros(40),t*0]
    C=B.copy()
    C[:,0]-=5
    C[:,2]-=4
    good,bad=[clock(match,A,b) for b in (B,C)]
    return dict(anchors=match.n,lag=good.lag,hits=good.hits,wrong=bad.hits,
                confirmed=good.ok,replay=bad.ok)


if __name__=='__main__':
    write(OUT/'demo.json',example())
