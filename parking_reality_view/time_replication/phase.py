"""Temporal replication. The decision function sees geometry and local traces only."""
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
import config_tr
from witness import warp, normal, clock

LENGTH=388
PAD=16


@dataclass(frozen=True)
class Verdict:
    phase: int
    hits: int
    span: int
    mass: int
    rival: int
    remote: int
    clear: bool


def late(t,p,shift=0):
    """Sensor-side only, before tracking. Same duration regardless of clock step."""
    tt=t+shift
    keep=(tt>=6)&(tt<394)
    return tt[keep]-6,p[keep]


def concatenate(first,second):
    z=second.copy()
    # Distinct track indices and a guard band wider than the phase search.
    z[:,0]+=470
    z[:,5]+=np.max(first[:,5],initial=-1)+1
    return np.concatenate((first,z),axis=0)


def phase_table(c,a,b):
    """Cell = strongest directed match per left tick and phase. Remote shifts wrap."""
    blocks=np.zeros((LENGTH,LENGTH-2*PAD),dtype=np.int32)
    if c is not None and len(a) and len(b):
        a=a[(a[:,0]>=PAD)&(a[:,0]<LENGTH-PAD)]
        x=warp(c.matrix,a[:,1:3])
        u=normal(warp(c.matrix,a[:,1:3]+a[:,3:5])-x)
        v=normal(b[:,3:5])
        pairs=cKDTree(x).sparse_distance_matrix(cKDTree(b[:,1:3]),1.15,output_type='ndarray')
        i,j=pairs['i'],pairs['j']
        use=np.flatnonzero(np.sum(u[i]*v[j],axis=1)>=.85)
        i,j=i[use],j[use]
        w=np.floor(1000*np.exp(-.5*(pairs['v'][use]/.45)**2)+.5).astype(np.int32)
        t=a[i,0].astype(int)
        np.maximum.at(blocks,((b[j,0].astype(int)-t)%LENGTH,t-PAD),w)
    # Damp repeated evidence from one continuous passage. Keep exact integer arithmetic.
    sums=np.add.reduceat(blocks,np.arange(0,blocks.shape[1],25),axis=1,dtype=np.int64)
    mass=(6000*sums//(6000+sums)).sum(axis=1)
    return mass,blocks


def confirm(c,a,b,lag):
    """A fixed hypothesis, compared with nearby rival peaks and distant phase controls."""
    mass,weight=phase_table(c,a,b)
    local=range(-PAD,PAD+1)
    choice=max(range(lag-1,lag+2),key=lambda q:(mass[q],-abs(q-lag),-q))
    value=int(mass[choice])
    rival=max(int(mass[q]) for q in local if abs(q-lag)>1)
    remote=int(np.count_nonzero(mass[PAD+1:-PAD]>=value))
    match=np.flatnonzero(weight[choice]>=168)
    hits=len(match)
    span=int(np.ptp(match)) if hits else 0
    clear=hits>=8 and span>=10 and value>=4000 and value>rival and remote<=7
    return Verdict(choice,hits,span,value,rival,remote,clear)


def compare(c,first_a,first_b,second_a,second_b):
    """No clock-change labels, absolute timestamps, camera numbers or prior matches."""
    w=clock(c,first_a,first_b)
    p=clock(c,concatenate(first_a,second_a),concatenate(first_b,second_b))
    h=clock(c,second_a,second_b)
    r=confirm(c,second_a,second_b,w.lag)
    return w,p,h,r


def decisions(w,p,h,r):
    return w.ok,p.ok,w.ok and h.ok and abs(w.lag-h.lag)<=1,w.ok and r.clear
