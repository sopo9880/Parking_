"""Descriptive transfer to a disjoint future interval with no refitting or relinking."""
import argparse, sys
from types import SimpleNamespace
from collections import Counter
import numpy as np
from config_at import (SCENES,VIEWS,METHODS,need,store,read,write,where,key,local_inputs,cache,
                       pins,offline,OUT,HERE,digest)
from corpus import load_scene
from audit_rc import Grade
from audit_at import disk_grid,exposure,samples,warp
from measure_at import stations,benchmark
from scene_lm import project
from metric import map_points
from aisles import cover
from predict import hash_rows


def approach(x,n,road):
    # Separate construction of the speed support, without cross-window differences.
    p=x[:,:n]
    before=np.concatenate([p[:1],p[:1],p[:-2]])
    after=np.concatenate([p[2:],p[-1:],p[-1:]])
    span=np.full(len(p),4.)
    span[:2]=[2,3]
    span[-2:]=[3,2]
    speed_sq=((after-before)**2).sum(axis=-1)/(span[:,None]/5)**2
    take=(speed_sq>=.95**2)&np.isfinite(p).all(axis=-1)
    grid=cover(p[take],road)
    check=exposure(SimpleNamespace(x=x,moving_pool=n),road,120)
    need(np.array_equal(check,grid),'exposure mismatch')
    return grid


def forward(stage):
    d=read(store()/(stage+'-seal.json'))
    need(d['code']==pins() and d==read(OUT/(stage+'-seal.json')),'frozen run')
    raw_counts=read(store()/(stage+'-counts.json'))
    road=stations(benchmark()[2])
    alt=samples(Grade())[0]
    need(np.allclose(alt,road,rtol=0,atol=1e-12),'stations')
    out={}
    skipped=[]
    total=Counter()
    for sn in SCENES[stage]:
        paths=local_inputs(sn)
        with cache(paths['scene'].parent):
            raw=load_scene(sn)
        if len(raw.x)<1200:
            skipped.append(sn)
            continue
        now=approach(raw.x[:600],raw.moving_pool,road)
        later=approach(raw.x[600:1200],raw.moving_pool,road)
        del raw
        both=now&later
        new=later&~now
        by=out[str(sn)]={}
        for j in VIEWS[stage]:
            with np.load(where(sn,j),allow_pickle=False) as q:
                b={k:q[k] for k in q.files}
            need(hash_rows(b)==d['scenes'][str(sn)][j]['arrays'],'support')
            H=b['camera']
            G=b['base_calibration']
            scaled=map_points(G if len(G) else None,project(H,road))
            alternate=warp(G,warp(H,alt),True)
            r=by[j]=dict(stations=len(road),initial=int(now.sum()),future=int(later.sum()),
                         again=int(both.sum()),new=int(new.sum()))
            for m in METHODS:
                cloud=b[key('base',120)+'_'+m]
                marks=cover(cloud,scaled)
                need(np.array_equal(marks,disk_grid(cloud,alternate)),'query test')
                need(marks.sum()==raw_counts[str(sn)][j]['base_120']['routes'][m]['road'],'same support')
                r[m+'_marks']=int(marks.sum())
                r[m+'_again']=int((marks&both).sum())
                r[m+'_new']=int((marks&new).sum())
                r[m+'_matched']=int((marks&later).sum())
            total.update(r)
        print('disjoint interval',stage,sn,flush=True)
    result=dict(skipped=skipped,cases=out,counts=dict(total),
                verifier=digest(HERE/'holdout_at.py'),plan=digest(HERE/'TRANSFER_ko.md'))
    write(store()/(stage+'-forward.json'),result)
    print('future',stage,skipped,dict(total),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',nargs='+',choices=SCENES)
    sys.addaudithook(offline)
    for stage in p.parse_args().stage:
        forward(stage)
