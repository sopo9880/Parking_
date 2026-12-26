"""Only open the car polygons after all prediction pins pass."""
from collections import Counter,defaultdict
import sys
from records import CACHE,HOME,sha,read,np
from edges import inventory,edge_rows,INVENTORY_HASH
from edge_input import archive,POOLS
from rules import variants,ARMS
from transfer_eval import normal_photo,scope,public_score,old,g


def guarded():
    assert sum(1 for _ in edge_rows())==256
    assert len(inventory())==256


def references(chosen):
    from registry import meta_doc
    wanted={(r['source'],r['key']) for r in chosen}
    refs={}
    for name in POOLS:
        doc=meta_doc(archive(name))
        labels=defaultdict(list)
        for item in doc['annotations']:
            if (name,str(item['image_id'])) in wanted:
                assert not item.get('iscrowd')
                labels[item['image_id']].append(item)
        for photo in doc['images']:
            key=(name,str(photo['id']))
            if key not in wanted:
                continue
            assert (photo['height'],photo['width'])==(720,1280)
            refs[key]=dict(zone=photo.get('annotationsRectangle'),items=labels[photo['id']])
    assert set(refs)==wanted
    return refs


def clipped(p,y,r):
    lo=max(p.y,y)
    hi=min(p.b,r)
    if lo>=hi:
        return g.Patch(0,0,np.zeros((0,0),np.uint8))
    return g.Patch(p.x,lo,p.p[lo-p.y:hi-p.y])


def evidence(item,gt,off,end):
    aligned={}
    for a,pack in variants(item['p'],item['d']['idx']).items():
        pred=[]
        for pm in pack['m']:
            p=g.blob(pm,(end-off,1280))
            pred.append(g.Patch(p.x,p.y+off,p.p))
        sim=g.overlaps(pred,gt)
        aligned[a]={thr:set(g.match(sim,thr/100).values()) for thr in (50,75)}
    return aligned


def edge_score():
    sys.path.append(str(HOME/'ParkingVehicleMasks20261217/deps'))
    rows=inventory()
    refs=references(rows)
    out=defaultdict(lambda:defaultdict(Counter))
    totals=defaultdict(lambda:defaultdict(Counter))
    shifts=defaultdict(lambda:defaultdict(Counter))
    diag=defaultdict(lambda:defaultdict(Counter))
    for m,row in zip(rows,edge_rows(),strict=True):
        src=m['source']
        hw=(720,1280)
        boxes,gt,zone=scope(m,refs,hw,{})
        item=row['whole']
        normal_photo(item['p'],item['d'],hw,zone,boxes,gt,totals[src],shifts[src],diag[src])
        y,r=m['crop']
        crop=[clipped(p,y,r) for p in gt]
        partial={i for i,(a,b) in enumerate(zip(gt,crop)) if a.area<=4*b.area<=3*a.area}
        full={i for i,(a,b) in enumerate(zip(gt,crop)) if a.area==b.area}
        prev=evidence(item,gt,0,720)
        cut=evidence(row['cut'],crop,y,r)
        for a,c in [(a,out[src][a]) for a in ARMS]:
            c.update(images=1,original=len(gt),partial=len(partial),unclipped=len(full))
            for k in (50,75):
                before=prev[a][k]
                after=cut[a][k]
                c[f'pre{k}']+=len(before&partial)
                c[f'post{k}']+=len(after&partial)
                c[f'kept{k}']+=len(before&after&partial)
                c[f'unclipped_pre{k}']+=len(before&full)
                c[f'unclipped_post{k}']+=len(after&full)
    for obj in [out,totals,diag,shifts]:
        for name in POOLS:
            for a,c in obj[name].items():
                obj['pool'][a].update(c)
    return dict(camera_boundary=out,whole={k:{a:public_score(c) for a,c in v.items()}for k,v in totals.items()},
                whole_pairs=diag,shifts=shifts,inventory=INVENTORY_HASH,
                seal=sha(CACHE/'edge.json'),cost=read(CACHE/'edge.json')['resources'])
