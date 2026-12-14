"""Second calculation from native release files. Graph matching uses unweighted augmenting paths."""
from settings_local import (BASE,ROOT,STORE,save,sha,read,np,hashes,checked)
from head_control import PANEL as METHODS
from freeze import verify,LOCK
from direct import paths
from capture import files
from pklot import content
from io import BytesIO
from collections import defaultdict,Counter
from pathlib import Path
from math import sqrt,isclose
import csv
import json
import os
import zipfile
import tarfile
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


def counts(det,gt):
    # Test 2*intersection >= union, without normalization or IoU helper functions.
    x=np.asarray(det).reshape(-1,4)
    y=np.asarray(gt).reshape(-1,4)
    if not len(x) or not len(y):return 0,0
    def overlap(d):
        return np.clip(np.minimum(x[:,None,d+2],y[:,d+2])-np.maximum(x[:,None,d],y[:,d]),0,None)
    both=overlap(0)*overlap(1)
    union=((x[:,2]-x[:,0])*(x[:,3]-x[:,1]))[:,None]+(y[:,2]-y[:,0])*(y[:,3]-y[:,1])-both
    def edges(a):
        graph=csr_matrix(a&(union>0))
        return int((maximum_bipartite_matching(graph,perm_type='column')>=0).sum())
    return edges(2*both>=union),edges(4*both>=3*union)


def from_coco(items,keys):
    by=defaultdict(list)
    for v in items['annotations']:
        if v['image_id'] in keys:
            x,y,w,h=v['bbox']
            by[v['image_id']].append((x,y,x+w,y+h))
    for a in items['images']:
        idx=a['id']
        if idx not in keys:continue
        r=a.get('annotationsRectangle')
        rect=None if r is None else (r[0],r[1],r[0]+r[2],r[1]+r[3])
        yield keys[idx],rect,by[idx]


def inside(rect,rows):
    if rect is None:return rows
    x,y,u,v=rect
    return [(l,t,r,b) for l,t,r,b in rows if 2*x<=l+r<=2*u and 2*y<=t+b<=2*v]


def fetch():
    from inputs import ZIP
    from project import EPFL,CNR
    ref={}
    for cam in range(1,10):
        target=CNR.parent/f'annotations/original/cars/CNRPark-EXT/cnr-camera-{cam}_cars.tar.xz'
        with tarfile.open(target) as t:
            obj=json.load(t.extractfile(next(f for f in t if f.name.endswith('.json'))))
        keys={}
        for f in obj['images']:
            d,h,m,_=Path(f['file_name']).stem.split('_')
            keys[f['id']]=f'{cam}/{d}/{int(h)*60+int(m)}'
        for key,rect,labels in from_coco(obj,keys):ref['cnr',key]=(rect,labels)
    with zipfile.ZipFile(ZIP) as archive:
        for code,name in [('train','train'),('validation','val')]:
            obj=json.loads(archive.read(f'{code}/{name}_coco_annotations.json'))
            ids={r['id']:code+'/imgs/'+r['file_name'] for r in obj['images']}
            for key,_,boxes in from_coco(obj,ids):ref['ndis',key]=(None,boxes)
    with zipfile.ZipFile(EPFL/'public/multiclass_ground_truth.zip') as a:
        for c in range(6):
            for n in range(122,243):
                ref['epfl',f'{c}/{n}']=(None,[])
        for f in a.namelist():
            prefix='bounding_boxes_EPFL_cross/gt_files242_car/visible_frame/det_frame'
            if f.startswith(prefix) and f.endswith('.txt'):
                frame,cam=map(int,f[len(prefix):-4].split('_cam'))
                if frame<122:continue
                boxes=[[float(x) for x in line.split()] for line in a.read(f).splitlines() if line.split()]
                assert all(len(b)==4 for b in boxes)
                ref['epfl',f'{cam}/{frame}']=(None,boxes)
    schedule=read(files('public')[1])
    use={int(a['key']):a['source'] for a in schedule if a['source'].startswith('pk_')}
    for name in ['pucpr','ufpr04','ufpr05']:
        obj=json.loads(content(name))
        keys={f['id']:str(f['id']) for f in obj['images'] if f['id'] in use}
        for k,rect,gt in from_coco(obj,keys):ref[use[int(k)],k]=(rect,gt)
        del obj
    return ref


def site_check(site):
    schedule=read(files('site')[1])
    keys={r['key']:r['tick']//10 for r in schedule if r['tick'] is not None}
    with (BASE.parent/'sample_ground_truth.csv').open(encoding='utf-8-sig') as f:
        truth={sum(int(x)*y for x,y in zip(v['timestamp'].split(':'),[60,1],strict=True)):
               [int(v[f'cctv{i}_count']) for i in (1,2,3)] for v in csv.DictReader(f)}
    assert sorted(truth)==sorted(keys.values())==list(range(0,1231,10))
    acc={}
    for m in METHODS:
        samples={}
        with paths(m,'site')[0].open('rb') as f:
            for row in f:
                d=json.loads(row)
                if d['key'] not in keys:continue
                t=keys[d['key']]
                assert t not in samples
                samples[t]=[len(x)-y for x,y in zip(d['det'],truth[t],strict=True)]
        stats=site['counts']['all'][m]
        total=0
        assert len(samples)==124
        for c in range(3):
            e=[v[c] for v in samples.values()]
            a=stats['cameras'][c]
            assert sum(map(abs,e))==a['absolute'] and e.count(0)==a['exact']
            assert isclose(sqrt(sum(i*i for i in e)/124),a['rmse'])
            total+=sum(map(abs,e))
        assert total==stats['pooled']['absolute'] and list(samples.values()).count([0,0,0])==stats['exact_three']
        acc[m]=total
    return acc


def verify_transfers(agg):
    from freeze import BUNDLE
    from parking_refs import load,match
    from decisions import archives,lookup
    _,_,anchors,_,_,table,_=archives()
    patches,labels=load()
    pairing={c:match(loc,patches[c])[0] for c,loc in anchors.items()}
    all_records=read(BUNDLE)
    out={}
    for m in METHODS:
        numbers=Counter()
        for row,r in zip(all_records[m],table,strict=True):
            keys=list(lookup(r).values())
            if any(k not in labels for k in keys):continue
            gt={p for k in keys for p,on in labels[k].items() if on}
            nodes=set(map(tuple,row['active']))
            owner={v:v for v in nodes}
            def root(x):
                while owner[x]!=x:x=owner[x]
                return x
            for p,q in row['graph']['edges']:
                x,y=root(tuple(p)),root(tuple(q))
                if x!=y:owner[x]=y
            parts=defaultdict(set)
            for c,i in nodes:
                part=parts[root((c,i))]
                if i in pairing[c]:part.add(pairing[c][i])
            assert len(parts)==row['graph']['count']
            covered=[s for s in parts.values() if s]
            same=(len(covered)==len(gt) and all(len(x)==1 for x in covered)
                  and set().union(*covered)==gt)
            numbers.update(n=1,exact_locations=int(same),absolute=abs(len(covered)-len(gt)),
                           raw_absolute=abs(len(parts)-len(gt)))
        s=agg['results'][m]
        assert numbers['absolute']==s['mapped']['absolute'] and numbers['n']==s['mapped']['n']
        assert numbers['raw_absolute']==s['raw']['absolute']
        assert numbers['exact_locations']==s['account']['exact_locations']
        out[m]=numbers
    return out


def score():
    verify()
    ref=fetch()
    results=read(STORE/'public-result.json')
    views=read(STORE/'transfer-result.json')
    assert sha(LOCK)==results['parent']==views['parent']
    loc={}
    for m in METHODS:
        sums=defaultdict(Counter)
        with paths(m,'public')[0].open('rb') as f:
            for row in f:
                r=json.loads(row)
                key=r['source'],r['key']
                if key not in ref:continue
                rect,gt=ref[key]
                a=inside(rect,[q[:4] for q in r['det'][0]])
                b=inside(rect,gt)
                hits,strict=counts(a,b)
                sums[r['source']].update(n=1,displayed=len(a),reference=len(b),tp=hits,tp75=strict,
                         joint=int(len(a)==len(b)==hits),exact=int(len(a)==len(b)),absolute=abs(len(a)-len(b)))
        for ds,z in sums.items():
            displayed=results['metrics'][ds][m]
            for name,n in z.items():
                assert n==displayed[name],(m,ds,name,n,displayed[name])
        assert len(sums)==5
        loc[m]=sums
        print('Recount',m,sum(z['n'] for z in sums.values()),flush=True)
    del ref
    saved={}
    for src in ['public','site']:
        end=paths('A',src)[0]
        before=STORE/'initial-baseline'/end.name
        if not before.exists():continue
        checked(before,read(before.parent/paths('A',src)[1].name)['predictions'])
        c=Counter()
        with before.open('rb') as a,end.open('rb') as b:
            for x,y in zip(a,b,strict=True):
                u,v=json.loads(x),json.loads(y)
                assert u['key']==v['key'] and u['source']==v['source']
                for p,q in zip(u['det'],v['det'],strict=True):
                    c.update(images=1,counts=int(len(p)==len(q)),box_scores_identical=int(p==q))
        saved[src]=c
    verification=dict(parent=sha(LOCK),code=hashes('recount.py'),matched=loc,site_absolute=site_check(views['site']),
                      multi=verify_transfers(views['cnr']),repeat=saved)
    save(STORE/'independent.json',verification,True)
    print('Raw-count, position and group accounting verified',saved)


if __name__=='__main__':
    score()
