"""Prepare and seal support clouds before consulting any benchmark geometry."""
import argparse, sys, gc
from time import perf_counter
import numpy as np
from config_at import (SCENES, VIEWS, KINDS, TIMES, offline, need, store, local_inputs, cache,
                       where, pins, key, write, read)
from corpus import load_scene
from scene_lm import camera, stream, sensor
from predict import first, hash_rows
from rows import propose
from aisles import links, fit, trace


def scene(sn):
    files=local_inputs(sn)
    # Unprojected source and camera parameters never enter the trajectory classifier.
    centers,q=first(files)
    with cache(files['scene'].parent):
        raw=load_scene(sn)
    expect=raw.x[0]
    need(np.array_equal(centers,expect[np.isfinite(expect).all(1)]),'start order')
    return raw,q,centers


def observe(raw,sn,j):
    t,p,_=stream(raw,sn,j)
    cut=np.searchsorted(t,5*max(TIMES))
    return t[:cut],p[:cut]


def save(stage,sn,j,raw,q,centers):
    H=camera(raw,j)
    t,p=observe(raw,sn,j)
    # Compute causal links once. Earlier readouts crop them before smoothing.
    track=links(t,p)
    keys=dict(world=centers,camera=H)
    info={}
    seal=hash_rows(dict(t=t,p=p))
    for k in KINDS:
        marks=sensor(q,H,sn,k)
        result=propose(marks)
        G=fit(marks,'P')
        keys[k+'_calibration']=G if G is not None else np.empty((0,3))
        keys[k+'_sensor']=marks
        for m in ('O','R','V'):
            keys[k+'_'+m]=result[m]
        info[k]=dict(marks=len(marks),calibrated=G is not None,counts={})
        for sec in TIMES:
            traces=trace(G,t,p,track,sec)
            keys.update({key(k,sec)+'_'+m:v for m,v in traces.items()})
            info[k]['counts'][str(sec)]={m:len(v) for m,v in traces.items()}
    stamp=hash_rows(keys)
    dest=where(sn,j)
    if dest.exists():
        with np.load(dest,allow_pickle=False) as backup:
            need(hash_rows(backup)==stamp,'different stored predictions')
    else:
        with dest.open('xb') as file:
            np.savez_compressed(file,**keys)
    return dict(sensor_hash=seal,arrays=stamp,samples=info,
                observations={str(sec):int(np.searchsorted(t,5*sec)) for sec in TIMES},
                ticks=min(len(raw.x),5*max(TIMES)))


def run(stage):
    doc=dict(code=pins(),scenes={})
    for sn in SCENES[stage]:
        begin=perf_counter()
        raw,q,centers=scene(sn)
        out=doc['scenes'][str(sn)]={}
        for j in VIEWS[stage]:
            out[j]=save(stage,sn,j,raw,q,centers)
        del raw,q,centers
        gc.collect()
        print('sealed',sn,len(out),'lenses;',out[j]['observations']['120'],'centres in last view;',
              round(perf_counter()-begin,2),'s',flush=True)
    need(doc['code']==pins(),'mixed code')
    path=store()/(stage+'-seal.json')
    if path.exists():
        need(read(path)==doc,'different seal')
    write(path,doc)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',nargs='+',choices=SCENES)
    sys.addaudithook(offline)
    for stage in p.parse_args().stage:
        run(stage)
