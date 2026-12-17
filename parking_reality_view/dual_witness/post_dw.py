"""Post-hoc only. Recover reference identity AFTER all decisions, without publishing any IDs."""
import argparse, sys
from collections import Counter
import numpy as np
from config_dw import SPLIT, LAYOUTS, STRESS, EDGES, need, store, offline, get, save_distinct, digest, HERE
from score_dw import snapshot, sealed
from rig import original, sample
from predict import hash_rows


def identify(data,cam,window,stream,indices):
    marks=data[f'T{cam}{window}']
    if not len(marks):
        return np.empty(0,int)
    t,p=stream
    H=data[f'B{cam}']
    xy=(p@H[:2,:2].T+H[:2,2])/(p@H[2,:2]+H[2,2])[:,None]
    col=[]
    for tick,x,y,*_ in marks:
        a,b=np.searchsorted(t,[tick,tick+1])
        d=(xy[a:b,0]-x)**2+(xy[a:b,1]-y)**2
        valid=np.flatnonzero(d<1e-12)
        need(len(valid)==1,'ambiguous reference')
        col.append(indices[a+valid[0]])
    return np.array(col)


def selected(d,n,ids,real):
    i,j,replay=EDGES[n]
    f,s=d[f'T{i}0'],d[f'T{j}{int(replay)}']
    lag=int(d[f'V{n}'][2])
    H=d[f'P{n}']
    out={}
    for l,u in enumerate(f):
        t=int(u[0])
        eligible=np.flatnonzero(s[:,0]==t+lag)
        if not len(eligible):
            continue
        p=H@np.r_[u[1:3],1]
        q=H@np.r_[u[1:3]+u[3:5],1]
        pos=p[:2]/p[2]
        v=q[:2]/q[2]-pos
        for r in eligible:
            diff=np.linalg.norm(pos-s[r,1:3])
            direction=s[r,3:5]
            if diff<=.85 and v@direction>=.85*np.linalg.norm(v)*np.linalg.norm(direction):
                if t not in out or out[t][0]>diff:
                    out[t]=(diff,int(ids[i,0][l]),int(ids[j,int(replay)][r]))
    need(len(out)==int(d[f'V{n}'][3]),'witness count')
    vals=[(l,r) for _,l,r in out.values()]
    same=sum(l==r and l<real for l,r in vals)
    ghost=sum(l>=real or r>=real for l,r in vals)
    high=max(Counter(vals).values())
    return dict(ticks=len(vals),same=same,false=len(vals)-same-ghost,ghost=ghost,
                distinct=len(set(vals)),largest=high)


def run(stage):
    pins=sealed(stage)
    table={}
    for sn in SPLIT[stage]:
        x,q,_=original(sn)
        for k in LAYOUTS+STRESS:
            d=snapshot(pins,sn,k)
            ids={}
            sensor={}
            for i in range(3):
                e,series,index=sample(x,q,sn,k,i)
                sensor[f'Q{i}']=e.marks
                for j,(t,p) in enumerate(series):
                    sensor[f't{i}{j}']=t
                    sensor[f'p{i}{j}']=p
                for w in [0,1]:
                    ids[i,w]=identify(d,i,w,series[1+w],index[1+w])
            need(hash_rows(sensor)==pins['scenes'][str(sn)]['rigs'][str(k)]['observed'],'sensor replay')
            for n in range(5):
                if d[f'V{n}'][8]:
                    table[f'{sn}-{k}-{n}']=selected(d,n,ids,x.shape[1])
    doc=dict(verifier=digest(HERE/'post_dw.py'),groups=table)
    save_distinct(store()/(stage+'-evidence.json'),doc)
    print(stage,len(table),[(t,v) for t,v in table.items() if v['false'] or v['ghost']])
    print('normal positives',sum((Counter(v) for t,v in table.items()
           if t.split('-')[1]!='2' and int(t.split('-')[2])<2),Counter()))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',nargs='+',choices=SPLIT)
    sys.addaudithook(offline)
    for stage in p.parse_args().stage:
        run(stage)
