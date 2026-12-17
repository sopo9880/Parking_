"""Post-hoc diagnostic only. Source columns NEVER enter discovery or official scoring.
Conservatively remove every through sample on an anonymous chain that changed truth ID anywhere.
"""
import argparse, sys
from collections import Counter
import numpy as np
from config_at import (SCENES,VIEWS,OUT,HERE,store,key,local_inputs,cache,read,where,pins,write,need,offline,digest)
from corpus import load_scene
from scene_lm import project,stream
from aisles import links,slices,cover
from metric import map_points
from measure_rc import benchmark,back
from measure_at import positions,inside,stations
from audit_at import disk_grid
from predict import hash_rows


def audit_cloud(t,p,c,G):
    # Recover the original array order before the oracle exclusion, then test the source labels.
    points=map_points(G,p)
    kept=[]
    full=[]
    stats=Counter()
    for a in links(t,p):
        if not np.isfinite(points[a]).all():
            continue
        _,u,_=slices(t[a],points[a])
        if not len(u):
            continue
        bad=int(np.count_nonzero(np.diff(c[a])))
        stats.update(through_chains=1,mixed_chains=int(bad>0),jumps=bad)
        full.append(u)
        if bad==0:
            kept.append(u)
    def merge(traces):
        return np.concatenate(traces) if traces else np.empty((0,2))
    return merge(full),merge(kept),stats


def posthoc(stage):
    k='clean' if stage=='repeat' else 'base'
    d=read(OUT/(stage+'-seal.json'))
    need(d['code']==pins(),'frozen')
    cell,size,lines=benchmark()
    road=stations(lines)
    raw=read(store()/(stage+'-counts.json'))
    out={}
    total=Counter()
    for sn in SCENES[stage]:
        files=local_inputs(sn)
        with cache(files['scene'].parent):
            src=load_scene(sn)
        item=out[str(sn)]={}
        for j in VIEWS[stage]:
            t,p,c=stream(src,sn,j)
            stop=np.searchsorted(t,600)
            t,p,c=t[:stop],p[:stop],c[:stop]
            seal=d['scenes'][str(sn)][j]
            need(hash_rows(dict(t=t,p=p))==seal['sensor_hash'],'observation')
            with np.load(where(sn,j),allow_pickle=False) as data:
                b={name:data[name] for name in data.files}
            need(hash_rows(b)==seal['arrays'],'prediction')
            H=b['camera']
            G=b[k+'_calibration']
            need(len(G)==3,'missing estimate')
            full,kept,stats=audit_cloud(t,p,c,G)
            need(np.array_equal(full,b[key(k,120)+'_T']),'exact sample alignment')
            stats.update(support=len(full),excluded=len(full)-len(kept))
            recorded=raw[str(sn)][j][key(k,120)]
            for label,q in (('road',road),('cell',cell)):
                test=map_points(G,project(H,q))
                before=cover(full,test)
                after=disk_grid(kept,test)
                need(np.array_equal(after,cover(kept,test)) and not (after&~before).any(),'containment')
                need(int(before.sum())==recorded['routes']['T'][label],'match')
                stats[label]=int(before.sum())
                stats['retained_'+label]=int(after.sum())
            original=np.zeros(len(cell),bool)
            original[inside(b['world'],cell,size)]=True
            eligible=np.ones(len(cell),bool)
            eligible[inside(back(b[k+'_O'],H),cell,size)]=False
            V=b[k+'_V']
            masked=cover(kept,map_points(G,V))
            need(np.array_equal(masked,disk_grid(kept,map_points(G,V))),'proposals')
            score=positions(back(V[~masked],H),eligible,original,cell,size,lines)
            for field in ('hit','lane'):
                stats[field]=recorded['positions']['H'][field]
                stats['retained_'+field]=score[field]
                need(stats[field]<=score[field]<=recorded['positions']['V'][field],'candidate nesting')
            item[j]=dict(stats)
            total.update(stats)
        del src
        print('sensitivity',stage,sn,flush=True)
    write(store()/(stage+'-continuity.json'),dict(cases=out,totals=dict(total),source=digest(HERE/'continuity_at.py')))
    print(stage,dict(total),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',nargs='+',choices=['test','repeat'])
    sys.addaudithook(offline)
    for s in ap.parse_args().stage:
        posthoc(s)
