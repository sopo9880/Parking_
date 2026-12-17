"""Independent geometric scoring, integer checks, and a reference-only exposure diagnostic."""
from collections import Counter,defaultdict
import argparse, math, sys
import numpy as np
from config_at import (SCENES, VIEWS, KINDS, TIMES, METHODS, OPTIONS, key, need, read, write, store,
                       local_inputs, cache, where, offline, pins)
from corpus import load_scene, observe
from audit_rc import Grade, alternate_first
from scene_lm import sensor, camera
from motion import associate
from predict import hash_rows
from aisles import RADIUS


def samples(grade):
    positive=[]
    for (a,b),(c,d) in grade.paths:
        segments=max(1,math.ceil(math.hypot(c-a,d-b)))
        for i in range(segments):
            t=(i+.5)/segments
            positive.append([a*(1-t)+c*t,b*(1-t)+d*t])
    negative=[]
    for start,(x0,y0),(x1,y1),w,h in grade.blocks:
        need(start==len(negative),'cell sequence')
        for v in range(h):
            for u in range(w):
                negative.append([x0+(x1-x0)*(u+.5)/w,y0+(y1-y0)*(v+.5)/h])
    return np.asarray(positive),np.asarray(negative)


def warp(M,p,cut=False):
    if len(M)==0:
        return np.full_like(p,np.nan)
    out=M@np.vstack((p.T,np.ones(len(p))))
    if cut:
        out[:,out[2]<=.12]=np.nan
    return (out[:2]/out[2]).T


def disk_grid(cloud,queries,width=RADIUS):
    # Distances to nearby cells; no scipy tree, no shared coverage routine.
    grid=defaultdict(list)
    for x,y in cloud.tolist():
        grid[math.floor(x/width),math.floor(y/width)].append((x,y))
    def inside(x,y):
        if not (math.isfinite(x) and math.isfinite(y)):
            return False
        u,v=math.floor(x/width),math.floor(y/width)
        for col in range(u-1,u+2):
            for row in range(v-1,v+2):
                for a,b in grid.get((col,row),()):
                    if (x-a)**2+(y-b)**2<=width**2:
                        return True
        return False
    return np.asarray([inside(*q) for q in queries.tolist()],bool)


def exposure(raw,road,sec):
    # Post-prediction description, not room for algorithm decisions.
    x=raw.x[:sec*5,:raw.moving_pool]
    i=np.arange(len(x))
    lo=np.maximum(i-2,0)
    hi=np.minimum(i+2,len(x)-1)
    cond=np.linalg.norm(x[hi]-x[lo],axis=2)>=.95*((hi-lo)/5)[:,None]
    moving=x[cond&np.isfinite(x).all(2)]
    return disk_grid(moving,road,2.0)


def recount(b,g,refs,k,sec):
    road,cells=refs
    G,H=b[k+'_calibration'],b['camera']
    inv=np.linalg.solve(H,np.eye(3))
    def indices(points):
        return {g.index(x,y)[0] for x,y in points.tolist()}-{None}
    all_cells=set(range(len(cells)))
    before=indices(b['world'])
    seen=indices(warp(inv,b[k+'_O']))
    empty=all_cells-before
    target=all_cells-seen
    scope=dict(cell=len(cells),road=len(road),empty=len(empty),target=len(target),natural=len(empty&target),
               calibrated=int(len(G)>0))
    R,V=b[k+'_R'],b[k+'_V']
    all_query=np.vstack([warp(H,road),warp(H,cells),R,V])
    coords=warp(G,all_query,True)
    length=np.cumsum([len(road),len(cells),len(R)])
    routes,keep,claims={},{'R':R,'V':V},{}
    for m in METHODS:
        cloud=b[key(k,sec)+'_'+m]
        p,c,r,v=np.split(disk_grid(cloud,coords),length)
        claims[m]=p
        routes[m]=dict(road=int(p.sum()),cell=int(c.sum()),empty=len(empty&set(np.flatnonzero(c))),
                       evidence=len(cloud))
        keep[m]=R[~r]
        if m=='T':
            keep['H']=V[~v]
    pos={}
    for m,points in keep.items():
        correct=set()
        lane=outside=0
        for x,y in warp(inv,points).tolist():
            idx,u,v=g.index(x,y)
            if idx is None:
                outside+=1
                lane+=int(g.lane(x,y))
            elif idx not in seen and u<=.40 and v<=.35:
                correct.add(idx)
        pos[m]=dict(pred=len(points),hit=len(correct),natural=len(empty&correct),lane=lane,outside=outside)
    return dict(scope=scope,routes=routes,positions=pos),claims


def checks(records,doc,stage):
    ids=SCENES[stage]
    def extract(pool,kind,seconds,subset='NBC'):
        return [records[str(i)][j][key(kind,seconds)] for i in pool for j in VIEWS[stage] if j in subset]
    def count(rows,section,m,field):
        return sum(r[section][m][field] for r in rows)
    def coverage(rows,m):
        return count(rows,'routes',m,'road')/sum(r['scope']['road'] for r in rows)
    for sn in ids:
        pool=[i for i in ids if i!=sn]
        b=extract(pool,'base',120,'ANBC')
        c=extract(pool,'clean',120,'ANBC')
        a=doc['leave'][str(sn)]
        need(abs(coverage(b,'T')-coverage(b,'J')-a['road_delta'])<1e-12,'leave-out')
        need(count(c,'positions','V','lane')-count(c,'positions','H','lane')==a['lane_reduction'],'leave risk')
    if stage=='test':
        rows=extract(ids,'base',120)
        road=sum(r['scope']['road'] for r in rows)
        n=sum(r['scope']['cell'] for r in rows)
        e=sum(r['scope']['empty'] for r in rows)
        t,k,j=(count(rows,'routes',m,'road') for m in 'TKJ')
        a,b=(count(rows,'routes',m,'cell') for m in 'TK')
        gates=dict(through=10*t>=4*road,capture=k>0 and 100*t>=75*k,protected=100*a<=n,
                   untouched=e>0 and 100*count(rows,'routes','T','empty')<=2*e,half=b>0 and 2*a<=b,
                   placebo=100*(t-j)>=15*road,
                   views=all(coverage(extract(ids,'base',120,q),'T')>coverage(extract(ids,'base',120,q),'J') for q in 'NBC'),
                   drop_one=all(v['road_delta']>0 for v in doc['leave'].values()))
        need(doc['main']==gates and doc['decision']==all(gates.values()),'main')
    if stage=='repeat':
        rows=extract(ids,'clean',120)
        v,h=(count(rows,'positions',m,'lane') for m in 'VH')
        total,kept=(count(rows,'positions',m,'hit') for m in 'VH')
        gates=dict(lane=v>0 and 2*h<=v,preserve=total>0 and 50*kept>=49*total,
                   drop_one=all(x['lane_reduction']>0 for x in doc['leave'].values()))
        need(doc['secondary']==gates and doc['decision']==all(gates.values()),'secondary')


def verify(stage):
    frozen=read(store()/(stage+'-seal.json'))
    need(frozen['code']==pins(),'code')
    data=read(store()/(stage+'-counts.json'))
    doc=read(store()/(stage+'-results.json'))
    g=Grade()
    refs=samples(g)
    audit=Counter()
    totals=defaultdict(Counter)
    for sn in SCENES[stage]:
        files=local_inputs(sn)
        centers,q=alternate_first(files)
        with cache(files['scene'].parent):
            raw=load_scene(sn)
        exposure_at={sec:exposure(raw,refs[0],sec) for sec in TIMES}
        for j in VIEWS[stage]:
            seal=frozen['scenes'][str(sn)][j]
            with np.load(where(sn,j),allow_pickle=False) as pool:
                b={k:pool[k] for k in pool.files}
            need(hash_rows(b)==seal['arrays'],'frozen')
            H=camera(raw,j)
            need(np.array_equal(centers,b['world']) and np.array_equal(H,b['camera']),'geometry')
            arm='N' if j=='A' else j
            t,p,c=observe(raw,sn,arm,evaluation=j!='A')
            ix=t<600
            t,p,c=t[ix],p[ix],c[ix]
            need(hash_rows(dict(t=t,p=p))==seal['sensor_hash'],'anonymous stream')
            need({str(sec):int(np.count_nonzero(t<5*sec)) for sec in TIMES}==seal['observations'],'ticks')
            tr=associate(t,p)
            prefix=associate(t[t<150],p[t<150])
            need(np.array_equal(prefix,tr[:len(prefix)]),'future link leak')
            ix=np.argsort(tr,kind='stable')
            same=np.diff(tr[ix])==0
            audit.update(views=1,links=int(same.sum()),wrong_links=int((same&(np.diff(c[ix])!=0)).sum()),
                         observations=len(t))
            for k in KINDS:
                expected=sensor(q,H,sn,k)
                need(np.allclose(expected,b[k+'_sensor'],atol=1.1e-5,rtol=0),'outline')
                for sec in TIMES:
                    case,hit=recount(b,g,refs,k,sec)
                    need(case==data[str(sn)][j][key(k,sec)],('independent mismatch',sn,j,k,sec))
                    audit.update(cases=1,road_methods=len(METHODS),candidate_methods=len(OPTIONS))
                    a=totals[key(k,sec)]
                    used=exposure_at[sec]
                    a.update(exposed=int(used.sum()),stations=len(used))
                    for m in METHODS:
                        a[m+'_exposed']+=int((used&hit[m]).sum())
                        a[m+'_other']+=int((~used&hit[m]).sum())
                    need(not (hit['T']&~hit['K']).any() and not (hit['T']&~hit['D']).any(),'contained')
        print('recounted',stage,sn,flush=True)
        del raw
    checks(data,doc,stage)
    audit.update(mismatches=0,leave=len(SCENES[stage]))
    out=dict(audit=dict(audit),exposure={k:dict(v) for k,v in totals.items()})
    write(store()/(stage+'-audit.json'),out)
    print(out['audit'],out['exposure']['base_120'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',nargs='+',choices=SCENES)
    sys.addaudithook(offline)
    for stage in p.parse_args().stage:
        verify(stage)
