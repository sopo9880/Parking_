"""Projective scoring and time consistency after the public prediction fingerprints."""
import numpy as np
from config_tr import (SPLIT, LAYOUTS, EDGES, OUT, pins, private, need, read, get, save_distinct, store,
                       run_cli, validate_repeat)
from predict import hash_rows
from score_dw import p95
from summary_tr import summary, outcome


def locked(stage):
    s=read(store()/(stage+'-seal.json'))
    if stage!='dev' or (OUT/(stage+'-seal.json')).exists():
        need(get(stage+'-seal')==s,'unregistered prediction')
    need(s['code']==pins() and set(s['scenes'])==set(map(str,SPLIT[stage])),'different source')
    validate_repeat(stage,s['scenes'])
    return s


def load(s,sn,k):
    with np.load(private(sn,k),allow_pickle=False) as f:
        d=dict(f)
    need(hash_rows(d)==s['scenes'][str(sn)]['rigs'][str(k)]['bundle'],'different estimate')
    return d


def pack(a):
    return [int(z) if i not in (3,4) else round(float(z)*1000) for i,z in enumerate(a)]


def geometry(d,n,i,j):
    h=d[f'H{n}']
    left,right=d[f'R{i}'],d[f'R{j}']
    rect=[max(a,b) if idx%2==0 else min(a,b) for idx,(a,b) in enumerate(zip(left,right))]
    shared=rect[0]<rect[1] and rect[2]<rect[3]
    need(shared==(n!=2),'footprint')
    if not len(h) or not shared:
        return -1
    warp=np.linalg.solve(d[f'L{j}'],h@d[f'L{i}'])
    return max(p95(warp,rect),p95(np.linalg.inv(warp),rect))


def grade(d):
    g=[geometry(d,n,i,j) for n,(i,j,_,_) in enumerate(EDGES[:3])]
    out={}
    for n,(i,j,swap,step) in enumerate(EDGES):
        p95m=g[2 if n==2 else i]
        delta=int(d[f'O{i}'][0]-d[f'O{j}'][0])
        w,p,h=d[f'W{n}']
        start=delta-470*swap
        end=delta+470*swap+step
        out[str(n)]=dict(mm=round(1000*p95m) if p95m>=0 else -1,geo=int(0<=p95m<=1.25),
                         ref=start,later=end,first=pack(w),pool=pack(p),second=pack(h),
                         confirm=d[f'Rcheck{n}'].tolist(),take=d[f'A{n}'].tolist())
    return out


def run(stage):
    s=locked(stage)
    counts={str(sn):{str(k):grade(load(s,sn,k)) for k in LAYOUTS} for sn in SPLIT[stage]}
    totals=summary(stage,counts)
    save_distinct(store()/(stage+'-counts.json'),counts)
    save_distinct(store()/(stage+'-results.json'),totals)
    print(stage,totals['positive'],totals.get('regression',{}),flush=True)
    for m,t in totals['method'].items():
        print(m,t['near'],{g:t[g]['bad'] for g in t if g!='near'})
    if stage=='test':
        print(outcome(read(store()/'june-results.json'),totals))


if __name__=='__main__':
    run_cli(run)
