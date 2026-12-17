"""Purely synthetic geometry: nothing is copied from a scene to the diagram."""
import numpy as np
from rows import propose
from settings import write, REPORT, need


def counts():
    omit=[[1,2,5],[3,5],[5,8],[5,9]]
    centers=np.array([[i*2.6,j*6] for j in range(4) for i in range(11) if i not in omit[j]])
    q=centers[:,None]+np.array([[-1,-2.35],[-1,2.35],[1,2.35],[1,-2.35]])
    pred=propose(q)
    def cells(k):
        a=pred[k]/[2.6,6]
        need(np.allclose(a,a.round(),atol=1e-7),'toy mismatch')
        return sorted((a[:,1].round()*11+a[:,0].round()).astype(int).tolist())
    toy={k:cells(k) for k in ('O','R','V')}
    need(toy['R']==[1,2,5,14,16,27,30,38,42] and toy['V']==[1,2,14,30,42],'examples')
    return toy


if __name__=='__main__':
    write(REPORT/'demo.json',counts())
