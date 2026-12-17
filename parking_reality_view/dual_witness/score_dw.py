"""After posting the digest, recover only error metrics, not matches or map coordinates."""
import argparse, sys
import numpy as np
from config_dw import (SPLIT, EDGES, LAYOUTS, STRESS, pins, need, private, read, get, save_distinct,
                       store, offline, OUT)
from predict import hash_rows
from summary_dw import summarize


def sealed(stage):
    s=read(store()/(stage+'-seal.json'))
    if stage!='dev' or (OUT/(stage+'-seal.json')).exists():
        need(s==get(stage+'-seal'),'not the registered prediction')
    need(s['code']==pins() and set(s['scenes'])==set(map(str,SPLIT[stage])),'sealed conditions')
    return s


def snapshot(seal,sn,k):
    with np.load(private(sn,k),allow_pickle=False) as f:
        data=dict(f)
    need(hash_rows(data)==seal['scenes'][str(sn)]['rigs'][str(k)]['bundle'],'prediction mismatch')
    return data


def p95(M,box):
    u,v=np.meshgrid(np.linspace(*box[:2],9),np.linspace(*box[2:],9))
    z=np.stack([u.ravel(),v.ravel(),np.ones(81)],axis=1)
    d=z@M.T
    if not np.isfinite(d).all() or np.max(d[:,2])*np.min(d[:,2])<=0:
        return 1e6
    r=np.linalg.norm(d[:,:2]/d[:,2:]-z[:,:2],axis=1)
    return float(min(np.partition(r,76)[76],1e6))


def evaluate(d,n):
    i,j,s=EDGES[n]
    row=d[f'V{n}']
    a,b=d[f'L{i}'],d[f'L{j}']
    H=d[f'H{n}']
    lo,hi=d[f'R{i}'],d[f'R{j}']
    box=np.array([max(lo[0],hi[0]),min(lo[1],hi[1]),max(lo[2],hi[2]),min(lo[3],hi[3])])
    spatial=box[0]<box[1] and box[2]<box[3]
    need(spatial==(n!=2),'layout')
    delta=int(d[f'O{i}'][0]-d[f'O{j}'][0])
    d95=-1
    if spatial and H.size:
        G=np.linalg.solve(b,H@a)
        d95=max(p95(G,box),p95(np.linalg.inv(G),box))
    return dict(fit=int(bool(H.size)),inliers=int(row[0]),mass=round(1000*row[1]),
                geo=int(0<=d95<=1.25),mm=round(1000*d95) if d95>=0 else -1,
                ref=delta if not s else delta-470,lag=int(row[2]),hits=int(row[3]),span=int(row[4]),
                peak=round(row[5]*1000),other=round(row[6]*1000),links=int(row[7]),accept=int(row[8]))


def evaluate_stage(stage):
    s=sealed(stage)
    counts={}
    for sn in SPLIT[stage]:
        conditions=counts[str(sn)]={}
        for k in LAYOUTS+STRESS:
            d=snapshot(s,sn,k)
            conditions[str(k)]={str(n):evaluate(d,n) for n in range(len(EDGES))}
    report=summarize(counts,stage)
    save_distinct(store()/(stage+'-counts.json'),counts)
    save_distinct(store()/(stage+'-results.json'),report)
    print(stage,report['gates'],report['waterfall'],report['rank'],flush=True)
    for m,r in report['normal'].items():
        print(m,r['near'],r['apart']['approved'],r['replay']['approved'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',nargs='+',choices=SPLIT)
    sys.addaudithook(offline)
    for stage in p.parse_args().stage:
        evaluate_stage(stage)
