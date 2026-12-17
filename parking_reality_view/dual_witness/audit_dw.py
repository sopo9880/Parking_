"""Independent scorer. No call to witness.py, score_dw.py or the public summarizer."""
import argparse, math, sys
from collections import Counter
import numpy as np
from config_dw import (SPLIT, LAYOUTS, STRESS, pins, need, private, get, save_distinct, read, store,
                       offline, OUT)
from predict import hash_rows


def recheck_clock(P,a,b):
    if not len(P):
        return (0,0,0,0,0,0,0)
    # Time buckets, not the space/time tree. A single highest-weight pair per tick.
    times={}
    for row in b:
        times.setdefault(int(row[0]),[]).append(row)
    cells=[dict() for _ in range(21)]
    for u in a:
        t=int(u[0])
        z=P@np.r_[u[1:3],1.]
        p=z[:2]/z[2]
        zz=P@np.r_[u[1:3]+u[3:5],1.]
        dx,dy=zz[:2]/zz[2]-p
        for t1 in range(t-10,t+11):
            for v in times.get(t1,()):
                r=math.hypot(p[0]-v[1],p[1]-v[2])
                if r>1.15:
                    continue
                dot=dx*v[3]+dy*v[4]
                if dot<.85*max(1e-8,math.hypot(dx,dy))*max(1e-8,math.hypot(*v[3:5])):
                    continue
                row=cells[t1-t+10]
                if t not in row or r<row[t][0]:
                    row[t]=(r,int(u[-1]),int(v[-1]))
    if not any(cells):
        return (0,0,0,0,0,0,0)
    mass=[sum(math.exp(-(p[0]/.45)**2/2) for p in row.values()) for row in cells]
    best=max(range(21),key=mass.__getitem__)
    peak=mass[best]
    other=max(x for j,x in enumerate(mass) if abs(best-j)>1)
    hits={t:p[1:] for t,p in cells[best].items() if p[0]<=.85}
    span=max(hits)-min(hits) if hits else 0
    accept=len(hits)>=10 and span>=12 and peak>=12 and peak>1.4*other
    return (best-10,len(hits),span,round(peak*1000),round(other*1000),len(set(hits.values())),int(accept))


def error(d,i,j,n):
    a,b=d[f'R{i}'],d[f'R{j}']
    x0,y0=np.maximum(a[::2],b[::2])
    x1,y1=np.minimum(a[1::2],b[1::2])
    if x0>=x1 or y0>=y1 or not len(d[f'H{n}']):
        return -1,-1,0
    errs=[]
    for left,right,back in [(i,j,False),(j,i,True)]:
        lens=d[f'L{left}']
        src=d[f'B{left}']
        dst=d[f'L{right}']
        target=d[f'B{right}']
        points=[]
        signs=[]
        for r in range(9):
            for c in range(9):
                x,y=(x0*(8-r)+x1*r)/8,(y0*(8-c)+y1*c)/8
                a=src@(lens@[x,y,1])
                z=np.linalg.solve(d[f'P{n}'],a) if back else d[f'P{n}']@a
                w=np.linalg.solve(dst,np.linalg.solve(target,z))
                signs.append(w[2])
                points.append(math.hypot(w[0]/w[2]-x,w[1]/w[2]-y))
        errs.append(min(1e6,sorted(points)[math.ceil(.95*81)-1]) if min(signs)*max(signs)>0 else 1e6)
    return round(1000*max(errs)),max(errs),162


def run(stage):
    docs={k:read(store()/f'{stage}-{k}.json') for k in ['seal','counts','results']}
    seal,counts,total=[docs[x] for x in ('seal','counts','results')]
    if stage!='dev' or (OUT/(stage+'-seal.json')).exists():
        need(seal==get(stage+'-seal'),'wrong test predictions')
    need(seal['code']==pins(),'frozen implementation')
    seen=Counter()
    details={}
    for sn in SPLIT[stage]:
        for k in LAYOUTS+STRESS:
            with np.load(private(sn,k),allow_pickle=False) as f:
                d=dict(f)
            need(hash_rows(d)==seal['scenes'][str(sn)]['rigs'][str(k)]['bundle'],'hash')
            for n,(i,j,w) in enumerate(((0,1,0),(1,2,0),(0,2,0),(0,1,1),(1,2,1))):
                r=counts[str(sn)][str(k)][str(n)]
                mm,raw,size=error(d,i,j,n)
                seen['grid_points']+=size
                expected=int(d[f'O{i}'][0])-int(d[f'O{j}'][0])-w*94*5
                need(r['mm']==mm and r['geo']==int(0<=raw<=1.25) and r['ref']==expected,'spatial')
                clock=recheck_clock(d[f'P{n}'],d[f'T{i}0'],d[f'T{j}{w}'])
                need(clock==tuple(r[t] for t in ('lag','hits','span','peak','other','links','accept')),
                     ('clock',sn,k,n))
                seen['cases']+=1
                for method in ('G','W','Z'):
                    name=('normal' if k<2 else 'narrow',method,'near' if n<2 else 'apart' if n==2 else 'replay')
                    outcome=details.setdefault(name,Counter(n=0,approved=0,good=0,bad=0,unconfirmed=0))
                    take=bool(len(d[f'P{n}'])) if method=='G' else bool(clock[-1])
                    lag=0 if method=='Z' else clock[0]
                    hit=take and n<2 and 0<=raw<=1.25 and abs(lag-expected)<=1
                    outcome.update(n=1,approved=int(take),good=int(hit),bad=int(take and not hit),unconfirmed=int(not take))
                    seen['decisions']+=1
    for (name,m,g),values in details.items():
        for k,v in values.items():
            need(total[name][m][g][k]==v,'independent group totals')
            seen['totals']+=1
    report=dict(seen,errors=0)
    save_distinct(store()/(stage+'-audit.json'),report)
    print(stage,report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',nargs='+',choices=SPLIT)
    sys.addaudithook(offline)
    for stage in p.parse_args().stage:
        run(stage)
