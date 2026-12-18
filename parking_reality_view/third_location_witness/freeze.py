from itertools import combinations
import sys,numpy as np
from shared import P,C,dump,sha
sys.path.insert(0,str(P.parent/'anchor_transfer'))
from paths import models
from transfer import xy,propose,transform
from witness import path,adjudicate

def make(model):
    cams=model['views'];pts={k:xy(model['locations'][str(k)]) for k in cams}
    edges={};direct={};seeds={};rank={}
    for a,b in combinations(cams,2):
        seed=sorted((i,j) for (s,i),(t,j) in model['retained'] if (s,t)==(a,b))
        w=propose(pts[a],pts[b],seed,'A')
        public=[(i,j,'S') for i,j in seed]+[(i,j,'A') for i,j in w]
        assert len({i for i,j,s in public})==len({j for i,j,s in public})==len(public)
        edges[a,b]=public;edges[b,a]=[(j,i,t) for i,j,t in public]
        direct[a,b]=set(w);seeds[a,b]=set(seed);rk={}
        if w:
            i,j=np.asarray(seed).T;x,y=pts[a],pts[b]
            f=transform(x[i],y[j],x,'A');r=transform(y[j],x[i],y,'A')
            def spacing(z):
                d=np.linalg.norm(z[:,None]-z[None,:],axis=2);np.fill_diagonal(d,np.inf);return d.min(1)
            sx,sy=spacing(x),spacing(y)
            rk={(i,j):max(np.linalg.norm(f[i]-y[j])/sy[j],np.linalg.norm(r[j]-x[i])/sx[i]) for i,j in w}
        rank[a,b]=rk
    rows=[]
    for a,b in combinations(cams,2):
        c=next(n for n in cams if n not in (a,b))
        norm=path(edges[a,c],edges[c,b],len(pts[c]))
        neg=path(edges[a,c],edges[c,b],len(pts[c]),1)
        w=adjudicate(direct[a,b],seeds[a,b],rank[a,b],norm,neg)
        rows.append(dict(a=a,b=b,c=c,primary=c==min(set(range(1,10))-{a,b}),choices=w))
    return rows
def main():
    m=models();rows=[r for model in m.values() for r in make(model)]
    C.mkdir(exist_ok=True);p=C/'frozen.json';dump(p,rows);(C/'seal.txt').write_text(sha(p),encoding='ascii');print('SEALED',len(rows),sha(p))
if __name__=='__main__':main()
