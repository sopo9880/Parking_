"""Frozen registration predictions; no reference error calculation here."""
import argparse, sys, time
import numpy as np
from config_dw import SPLIT, LAYOUTS, STRESS, EDGES, pins, need, private, save_distinct, store, offline
from predict import hash_rows
from rig import original, sample
from witness import anchor, movers, propose, clock, raster


def design(x,q,sn,k):
    views=[sample(x,q,sn,k,i) for i in range(3)]
    model=[anchor(e.marks,*series[0]) for e,series,_ in views]
    traces=[[movers(a,*z) for z in series[1:]] for a,(_,series,_) in zip(model,views)]
    return views,model,traces


def infer(model,traces):
    # The solver does not know which pairs, if any, have overlapping fields of view.
    out={}
    for i,a in enumerate(model):
        if a is not None:
            out[f'B{i}']=a.basis
        for s,f in enumerate(traces[i]):
            out[f'T{i}{s}']=f
    maps={}
    for n,(i,j,later) in enumerate(EDGES):
        if (i,j) not in maps:
            maps[i,j]=propose(model[i],model[j])
        c=maps[i,j]
        response=clock(c,traces[i][0],traces[j][int(later)])
        H=raster(model[i],model[j],c)
        out[f'H{n}']=H if H is not None else np.empty((0,3))
        out[f'P{n}']=c.matrix if c is not None else np.empty((0,3))
        out[f'V{n}']=np.array([0 if c is None else c.n,0 if c is None else c.strength,
                              response.lag,response.hits,response.span,response.peak,
                              response.competitor,response.pairs,int(response.ok)])
    return out


def predict(sn,k,x,q):
    views,model,traces=design(x,q,sn,k)
    out=infer(model,traces)
    sensor={}
    # Audit information joined only after the transforms/decisions have been returned.
    for i,(eye,series,_) in enumerate(views):
        out[f'L{i}']=eye.transform
        out[f'R{i}']=eye.bounds
        out[f'O{i}']=np.array([eye.offset],int)
        sensor[f'Q{i}']=eye.marks
        for j,(t,p) in enumerate(series):
            sensor[f't{i}{j}']=t
            sensor[f'p{i}{j}']=p
    digest=hash_rows(out)
    dest=private(sn,k)
    if dest.exists():
        with np.load(dest,allow_pickle=False) as saved:
            need(digest==hash_rows(saved),'existing bundle differs')
    else:
        with dest.open('xb') as stream:
            np.savez_compressed(stream,**out)
    return dict(bundle=digest,observed=hash_rows(sensor),centres=sum(len(v) for n,v in sensor.items()
                       if n.startswith('t')),outlines=sum(len(m[0].marks) for m in views))


def run(stage):
    seal=dict(code=pins(),scenes={})
    for sn in SPLIT[stage]:
        t=time.perf_counter()
        x,q,hh=original(sn)
        data={}
        for k in LAYOUTS+STRESS:
            data[str(k)]=predict(sn,k,x,q)
        seal['scenes'][str(sn)]=dict(inputs=hh,rigs=data)
        print(stage,sn,'sealed',round(time.perf_counter()-t,1),'s',flush=True)
    need(seal['code']==pins(),'mixed code')
    save_distinct(store()/(stage+'-seal.json'),seal)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',nargs='+',choices=SPLIT)
    sys.addaudithook(offline)
    for stage in p.parse_args().stage:
        run(stage)
