"""After scoring: are two windows supported by distinct source vehicles?

No per-vehicle data leave memory. Integer ties use nearest residual only for this diagnostic.
"""
from collections import Counter
import math
import numpy as np
from config_tr import (SPLIT,LAYOUTS,EDGES,need,store,save_distinct,digest,HERE,run_cli,read)
from score_tr import locked,load
from rig import original,sample
from predict import hash_rows
from phase import late
from post_dw import identify
from audit_tr import match_rows


def ids(d,i,tag,seq,index):
    window=tag+1 if tag in (0,1) else 1 if tag==2 else 2
    t,p=seq[window]
    ref=index[window]
    if tag>=2:
        step=0 if tag==2 else tag-10
        _,ref=late(t,ref,step)
        t,p=late(t,p,step)
    tracks=d[f'T{i}_{tag}']
    if not len(tracks):
        return np.empty(0,int)
    return identify({f'T{i}0':tracks,f'B{i}':d[f'B{i}']},i,0,(t,p),ref)


def assign(P,a,b,ia,ib,lag,hits,real,secondary):
    # Audit-only lookup indices; local track labels remain in the immutable bundle.
    x,y=a.copy(),b.copy()
    x[:,-1]=ia
    y[:,-1]=ib
    win={}
    for t,tt,r,i,j in match_rows(P,x,y):
        if tt!=t+lag:
            continue
        if secondary:
            if not 16<=t<=371 or math.floor(1000*math.exp(-.5*(r/.45)**2)+.5)<168:
                continue
        elif r>.85:
            continue
        if t not in win or win[t][0]>r:
            win[t]=(r,i,j)
    need(len(win)==hits,'number of supporting ticks')
    same=Counter(i for _,i,j in win.values() if i==j and i<real)
    fake=sum(i>=real or j>=real for _,i,j in win.values())
    good=sum(same.values())
    return dict(ticks=hits,same=good,other=hits-good-fake,clutter=fake,unique=len(same)),set(same)


def probe(d,n,labels,real):
    i,j,swap,step=EDGES[n]
    a,b=10,2 if swap else 10+step
    P=d[f'P{n if n==2 else i}']
    baseline=d[f'W{n}'][0]
    check=d[f'Rcheck{n}']
    f,old=assign(P,d[f'T{i}_0'],d[f'T{j}_{swap}'],labels[i,0],labels[j,swap],
                 int(baseline[0]),int(baseline[1]),real,False)
    s,new=assign(P,d[f'T{i}_{a}'],d[f'T{j}_{b}'],labels[i,a],labels[j,b],
                 int(check[0]),int(check[1]),real,True)
    return dict(early=f,late=s,common=len(old&new),fresh=len(new-old))


def run(stage):
    seal=locked(stage)
    results={}
    for sn in SPLIT[stage]:
        x,q,_=original(sn)
        for k in LAYOUTS:
            d=load(seal,sn,k)
            chosen=[n for n in range(13) if int(d[f'A{n}'][3])]
            keys=set()
            for n in chosen:
                i,j,swap,step=EDGES[n]
                keys.update(((i,0),(j,swap),(i,10),(j,2 if swap else 10+step)))
            labels,sensor={},{}
            for i in range(3):
                eye,seq,index=sample(x,q,sn,k,i)
                sensor[f'Q{i}']=eye.marks
                for z,(t,p) in enumerate(seq):
                    sensor[f't{i}{z}']=t
                    sensor[f'p{i}{z}']=p
                for u,v in sorted(keys):
                    if u==i:
                        labels[i,v]=ids(d,i,v,seq,index)
            need(hash_rows(sensor)==seal['scenes'][str(sn)]['rigs'][str(k)]['observed'],'observations')
            for n in chosen:
                results[f'{sn}-{k}-{n}']=probe(d,n,labels,x.shape[1])
    info=dict(verifier={p.name:digest(p) for p in [HERE/'post_tr.py',HERE.parent/'dual_witness'/'post_dw.py']},
              groups=results)
    save_distinct(store()/(stage+'-evidence.json'),info)
    pos=[v for key,v in results.items() if int(key.split('-')[-1])<2]
    print(stage,len(pos),'positive approvals of',len(results),
          'fresh',sum(v['fresh']>0 for v in pos),'in common',sum(v['common']>0 for v in pos),
          'early',sum((Counter(r['early']) for r in pos),Counter()),
          'later',sum((Counter(r['late']) for r in pos),Counter()),flush=True)


if __name__=='__main__':
    run_cli(run)
