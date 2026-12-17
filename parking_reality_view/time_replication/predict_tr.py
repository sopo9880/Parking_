"""Seal observation and estimate fingerprints before reading projected errors."""
import time
import numpy as np
from config_tr import (EDGES, LAYOUTS, SPLIT, pins, private, validate_repeat, need, save_distinct,
                       store, run_cli)
from predict import hash_rows
from rig import original, sample
from witness import anchor, movers, propose, raster
from phase import late, compare, decisions


def track(model,obs):
    # First two full windows are also needed for exact DW01 replay.
    a,b=obs[1:]
    traces={0:movers(model,*a),1:movers(model,*b)}
    traces[2]=movers(model,*late(*a))
    for step in (0,-6,6,-3,3):
        traces[10+step]=movers(model,*late(*b,step))
    return traces


def response(w):
    return [w.lag,w.hits,w.span,w.peak,w.competitor,w.pairs,int(w.ok)]


def estimate(views):
    model=[anchor(marks,*seq[0]) for marks,seq in views]
    traces=[track(m,seq) for m,(_,seq) in zip(model,views)]
    data={}
    for i,m in enumerate(model):
        if m is not None:
            data[f'B{i}']=m.basis
        for tag,z in traces[i].items():
            data[f'T{i}_{tag}']=z
    maps={}
    for n,(i,j,swap,step) in enumerate(EDGES):
        if (i,j) not in maps:
            c=propose(model[i],model[j])
            maps[i,j]=c
            H=raster(model[i],model[j],c)
            data[f'H{n}']=H if H is not None else np.empty((0,3))
            data[f'P{n}']=c.matrix if c is not None else np.empty((0,3))
            data[f'G{n}']=np.array([c.n,c.strength] if c is not None else [0.,0.])
        c=maps[i,j]
        w,p,h,r=compare(c,traces[i][0],traces[j][swap],traces[i][10],traces[j][2 if swap else 10+step])
        data[f'W{n}']=np.array([response(v) for v in (w,p,h)])
        data[f'Rcheck{n}']=np.array([r.phase,r.hits,r.span,r.mass,r.rival,r.remote,int(r.clear)],np.int64)
        data[f'A{n}']=np.array(decisions(w,p,h,r),np.int32)
    return data


def compute(sn,k,x,q):
    streams=[sample(x,q,sn,k,i) for i in range(3)]
    data=estimate([(e.marks,seq) for e,seq,_ in streams])
    # Add blinded scorer data only after inference.
    sensor={}
    for i,(e,seq,_) in enumerate(streams):
        data[f'R{i}']=e.bounds
        data[f'O{i}']=np.array([e.offset],int)
        data[f'L{i}']=e.transform
        sensor[f'Q{i}']=e.marks
        for j,(t,p) in enumerate(seq):
            sensor[f't{i}{j}']=t
            sensor[f'p{i}{j}']=p
    hh=hash_rows(data)
    where=private(sn,k)
    if where.exists():
        with np.load(where,allow_pickle=False) as a:
            need(hash_rows(a)==hh,'stored prediction differs')
    else:
        with where.open('xb') as f:
            np.savez_compressed(f,**data)
    return dict(bundle=hh,observed=hash_rows(sensor),centres=sum(len(v) for tag,v in sensor.items()
                   if tag.startswith('t')),outlines=sum(len(v[0].marks) for v in streams))


def run(stage):
    s=dict(code=pins(),scenes={})
    for sn in SPLIT[stage]:
        start=time.perf_counter()
        x,q,hh=original(sn)
        runs={str(k):compute(sn,k,x,q) for k in LAYOUTS}
        s['scenes'][str(sn)]=dict(inputs=hh,rigs=runs)
        print(stage,sn,'sealed',round(time.perf_counter()-start,1),'s',flush=True)
    need(s['code']==pins(),'changed implementation')
    validate_repeat(stage,s['scenes'])
    save_distinct(store()/(stage+'-seal.json'),s)


if __name__=='__main__':
    run_cli(run)
