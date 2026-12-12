"""Seal anonymous predictions per camera pair. No field images or identity scoring here."""
import argparse
from itertools import combinations
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
import os
import numpy as np

from align import train,payload,valid,link,inside,EMPTY
from observations import anonymous,scenes,activity,correspondence,identity
from base import OUT,dump,sha,read


def predict(setting):
    a,b,stop,start,delay=setting
    x,y=a[:stop],b[:stop]
    fit=train(x,y,2,[0])
    models={}
    # A second camera is delayed by 2 ticks. All training observations precede scoring.
    if delay:
        m=train(x,[EMPTY,EMPTY]+y[:-2],2,range(-4,5))
        models=dict(selected=m['lag'],gap=m['gap'],eligible=m['ok'],
                    peak=max(item['score'] for item in m['lag_profile']))
    acts=[activity(p) for p in (x,y)]
    estimates=[]
    for interval in (slice(None),slice(None,stop//2),slice(stop//2,None)):
        p,q=[f[interval] for f in acts]
        estimates.append((identity.excess(p,q),identity.excess(q,p)))
    nominations={key:[] for key in 'BCDE'}
    for t,(p,q) in enumerate(zip(a[start:],b[start:],strict=True)):
        if not len(p) or not len(q):continue
        trial=correspondence(p,q,*estimates[0])
        nominations['B'] += [[t,int(i),int(j)] for i,j in zip(*np.where(trial))]
        if trial.any():
            kept=trial&correspondence(p,q,*estimates[1])&correspondence(p,q,*estimates[2])
            nominations['E'] += [[t,int(i),int(j)] for i,j in zip(*np.where(kept))]
        i,j=link(p,q,fit['H'])
        nominations['C'] += [[t,int(m),int(n)] for m,n in zip(i,j)]
        if fit['ok'] and len(i):
            mask=inside(fit['supports'][0],p[i])&inside(fit['supports'][1],q[j])
            nominations['D'] += [[t,int(m),int(n)] for m,n in zip(i[mask],j[mask])]
    return dict(train=fit,delay_test=models,nominations=nominations)


def run(workers):
    t=perf_counter()
    prior=OUT/'pairs-private'
    prior.mkdir(exist_ok=True)
    seal={}
    fingerprints={m:sha(Path(__file__).with_name(m)) for m in
                  ['align.py','public_infer.py','observations.py']}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name,obs,stop,start in scenes():
            path=name+'.json'
            if (prior/path).exists():
                record=read('pairs-private/'+path)
                if record['implementation']!=fingerprints:raise ValueError('Use a fresh output folder after changes')
            else:
                started=perf_counter()
                data=anonymous(obs)
                keys=list(combinations(range(len(data)),2))
                # Default release at 2 Hz. Only the declared pairs get artificial delays.
                runs=pool.map(predict,[(data[i],data[j],stop,start,name=='wildtrack' or (i,j)==(0,1))
                                       for i,j in keys])
                values={str(i)+'-'+str(j):v for (i,j),v in zip(keys,runs,strict=True)}
                record=dict(implementation=fingerprints,fit_end=stop,score_start=start,views=len(data),
                         pairs=values,seconds=perf_counter()-started)
                dump(path,record,prior)
            seal[path]=sha(prior/path)
            print('sealed',name,record['views'],round(record['seconds'],2),flush=True)
    dump('public-seal.json',dict(digests=seal,implementation=fingerprints,
        compute_s=sum(read('pairs-private/'+p)['seconds'] for p in seal),
        last_invocation_s=perf_counter()-t))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=3)
    run(p.parse_args().workers)
