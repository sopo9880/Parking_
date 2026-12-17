"""Map-based scoring only. The algorithm does not import this module."""
import argparse, sys
import numpy as np
import yaml
from settings import (SCENES, VIEWS, KINDS, METHODS, offline, need, read, write, private_file,
                      store, MAP_PIN, digest, code_pins, REPORT)
from predict import hash_rows
from decision_rc import results


def benchmark():
    file=store()/'parking_map.yml'
    need(digest(file)==MAP_PIN,'map revision')
    raw=yaml.safe_load(file.read_bytes())
    cells=[]
    for block in raw['PARKING_AREAS'].values():
        for area in block['areas']:
            box=np.array(area['coords'] or block['bounds'])
            need(np.all(box[:,0]==box[[3,2,1,0],0]) and np.all(box[:,1]==box[[1,0,3,2],1]),'axis')
            lo=box.min(0)
            n,m=area['shape']
            delta=np.ptp(box,axis=0)/[m,n]
            for j in range(n):
                for i in range(m):
                    cells.append([lo+delta*[i+.5,j+.5],delta])
    center,size=np.asarray(cells).transpose(1,0,2)
    paths=np.array([r['bounds'] for r in raw['WAYPOINTS'].values()])
    return center,size,paths


def back(points,H):
    z=np.column_stack([points,np.ones(len(points))])
    world=z@np.linalg.inv(H).T
    need(np.isfinite(world).all() and (world[:,2]>0).all(),'projection')
    return world[:,:2]/world[:,2:]


def nearest(points,center,size):
    box=(points[:,None,:]-center)/size
    # Use the nearest box under the same normalized max-distance gate.
    dist=np.max(np.abs(box),axis=2)
    c=np.argmin(dist,axis=1)
    d=box[np.arange(len(points)),c]
    return c,np.abs(d)


def lanes(xy,routes):
    start=routes[None,:,0]
    d=routes[None,:,1]-start
    rel=xy[:,None]-start
    t=np.sum(rel*d,axis=-1)/np.maximum(1e-12,np.sum(d*d,axis=-1))
    v=rel-d*np.clip(t,0,1)[:,:,None]
    return (np.sum(v*v,axis=2)<=2.25).any(axis=1)


def score(bundle,truth,kind):
    center,size,paths=truth
    H=bundle['camera']
    obs=back(bundle[kind+'_O'],H)
    original=bundle['world']
    def inside(points,radius):
        c,d=nearest(points,center,size)
        return np.unique(c[(d<=radius).all(axis=1)])
    observed=inside(obs,.5)
    used=inside(original,.5)
    target=np.setdiff1d(np.arange(len(center)),observed)
    natural=np.setdiff1d(target,used)
    direct=inside(obs,[.40,.35])
    total=dict(cells=len(center),pre=len(original),direct=len(direct),input=len(obs),
               seen=len(observed),missing=len(target),natural=len(natural))
    out={}
    sets={}
    for m in METHODS:
        xy=back(bundle[kind+'_'+m],H)
        c,d=nearest(xy,center,size)
        within=(d<=.50).all(axis=1)
        filled=np.isin(c,observed)
        valid=(d<=[.40,.35]).all(axis=1)
        fine=(d<=.25).all(axis=1)
        good=valid&~filled
        winners=np.unique(c[good])
        strict=np.unique(c[fine&~filled])
        occupied=np.isin(winners,natural)
        in_path=lanes(xy[~within],paths)
        total_hits=np.union1d(direct,np.unique(c[valid]))
        sets[m]=winners
        out[m]=dict(pred=len(xy),hit=len(winners),strict=len(strict),natural=int(occupied.sum()),
                    outside=int((~within).sum()),lane=int(in_path.sum()),seen=int((within&filled).sum()),
                    edge=int((within&~filled&~valid).sum()),repeat=int(good.sum()-len(winners)),
                    whole=len(total_hits))
    common={m:len(np.intersect1d(sets[m],sets['R'])) for m in METHODS if m!='R'}
    return dict(scope=total,methods=out,both=common)


def evaluate(stage):
    pins=read(store()/(stage+'-seal.json'))
    need(pins['code']==code_pins(),'code changed')
    if stage=='test':
        need(read(REPORT/'test-seal.json')==pins,'first freeze test estimates')
    truth=benchmark()
    data={}
    for i in SCENES[stage]:
        data[str(i)]={}
        for view in VIEWS[stage]:
            with np.load(private_file(stage,i,view),allow_pickle=False) as f:
                bundle={k:f[k] for k in f.files}
            need(hash_rows(bundle)==pins['scenes'][str(i)][view]['arrays'],'predictions')
            data[str(i)][view]={kind:score(bundle,truth,kind) for kind in KINDS}
    doc=results(data,stage)
    write(store()/(stage+'-counts.json'),data)
    write(store()/(stage+'-results.json'),doc)
    print('cells, waypoints',len(truth[0]),len(truth[-1]))
    for k,cell in doc['pooled'].items():
        print(k,cell['scope'])
        for m,v in cell['methods'].items():
            print(m,v['pred'],v['hit'],v['lane'],[round((v[key] or 0)*100,2) for key in ('precision','recall','f1','lane_fraction')])
    print(doc.get('decision','development'))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=SCENES)
    sys.addaudithook(offline)
    evaluate(ap.parse_args().stage)
