"""The map enters here, after prediction. No access to annotation identities."""
import argparse, sys
import numpy as np
from config_at import (OUT, ROOT, SCENES, VIEWS, KINDS, TIMES, METHODS,
                       offline, need, store, read, write, where, pins, key)
from aisles import cover
from predict import hash_rows
from scene_lm import project
from metric import map_points
from measure_rc import benchmark, back, nearest, lanes
from judge_at import summarize


def stations(paths):
    out=[]
    for u,v in paths:
        n=max(1,int(np.ceil(np.linalg.norm(u-v))))
        out.append(u+((np.arange(n)+.5)/n)[:,None]*(v-u))
    return np.concatenate(out)


def inside(points,c,s):
    idx,d=nearest(points,c,s)
    return np.unique(idx[(d<=.5).all(1)])


def positions(xy,eligible,original,c,s,paths):
    idx,d=nearest(xy,c,s)
    within=(d<=.5).all(1)
    ok=(d<=[.4,.35]).all(1)&eligible[idx]
    hits=np.unique(idx[ok])
    bad=lanes(xy[~within],paths)
    return dict(pred=len(xy),hit=len(hits),natural=int((~original[hits]).sum()),
                outside=len(bad),lane=int(bad.sum()))


def case(b,k,sec,truth):
    c,s,paths,road=truth
    H=b['camera']
    G=b[k+'_calibration']
    if not len(G):
        G=None
    def local(p):
        return map_points(G,p)
    original=np.zeros(len(c),bool)
    original[inside(b['world'],c,s)]=True
    eligible=np.ones(len(c),bool)
    eligible[inside(back(b[k+'_O'],H),c,s)]=False
    scope=dict(cell=len(c),road=len(road),empty=int((~original).sum()),target=int(eligible.sum()),
               natural=int((eligible&~original).sum()),calibrated=int(G is not None))
    roadquery=local(project(H,road))
    cellquery=local(project(H,c))
    R,V=b[k+'_R'],b[k+'_V']
    table={'R':R,'V':V}
    routes={}
    for m in METHODS:
        cloud=b[key(k,sec)+'_'+m]
        assert cloud.ndim==2 and cloud.shape[1]==2 and np.isfinite(cloud).all()
        marked=cover(cloud,cellquery)
        routes[m]=dict(road=int(cover(cloud,roadquery).sum()),cell=int(marked.sum()),
                       empty=int((marked&~original).sum()),evidence=len(cloud))
        table[m]=R[~cover(cloud,local(R))]
        if m=='T':
            table['H']=V[~cover(cloud,local(V))]
    pos={m:positions(back(q,H),eligible,original,c,s,paths) for m,q in table.items()}
    return dict(scope=scope,routes=routes,positions=pos)


def prior_check(r,old):
    g=r['scope']
    need(g['target']==old['scope']['missing'] and g['natural']==old['scope']['natural'],'targets')
    for m in ('R','V'):
        need(all(old['methods'][m][s]==k for s,k in r['positions'][m].items()),'RC01 values')


def measure(stage):
    frozen=read(store()/(stage+'-seal.json'))
    need(frozen['code']==pins(),'code fingerprints')
    if stage!='dev':
        need(frozen==read(OUT/(stage+'-seal.json')),'record the sealed output before scoring')
    old=read(ROOT/'reports'/'row-completion'/'test-counts.json') if stage=='repeat' else None
    a=benchmark()
    bench=(*a,stations(a[2]))
    rows={}
    for i in SCENES[stage]:
        d=rows[str(i)]={}
        for j in VIEWS[stage]:
            with np.load(where(i,j),allow_pickle=False) as z:
                b={m:z[m] for m in z.files}
            need(hash_rows(b)==frozen['scenes'][str(i)][j]['arrays'],'array seal')
            e=d[j]={}
            for k in KINDS:
                for sec in TIMES:
                    r=case(b,k,sec,bench)
                    if old is not None:
                        prior_check(r,old[str(i)][j][k])
                    e[key(k,sec)]=r
    write(store()/(stage+'-counts.json'),rows)
    doc=summarize(rows,stage)
    write(store()/(stage+'-results.json'),doc)
    for tag,r in doc['pooled'].items():
        print(stage,tag,'probes',r['scope'])
        print('road, cell, empty',[(m,z['road'],z['cell'],z['empty']) for m,z in r['routes'].items()])
        print('hit, lane',[(m,z['hit'],z['lane']) for m,z in r['positions'].items()])
    print('decision',doc['decision'],doc['main'],doc['secondary'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',nargs='+',choices=SCENES)
    sys.addaudithook(offline)
    for stage in p.parse_args().stage:
        measure(stage)
