"""Second post-lock pass. Alternate count and overlap calculations use only local references."""
from collections import Counter,defaultdict
import sys
from records import (after_lock,CACHE,R,ROOT,PRIOR,BASE,np,read,sha,vm,NAMES,N)
from field_eval import parts,old
from transfer_eval import g
from edge_score import guarded,inventory,edge_rows,references
from lab import public_rows
from rules import ARMS,decide,variants
from evaluate_ive import export,gates
import audit as alt


def consistency(p,d,hw,full=False):
    # Use original detector row indexes, never merge identities.
    assert set(p)==set(BASE)
    raw=d['idx']
    assert all(len(ids)==len(set(ids)) for ids in raw.values())
    r={k:set(v) for k,v in raw.items()}
    assert r['A']==set(range(len(p['SN']['b'])))
    assert r['M']<=r['A'] and r['V']<=r['A']
    codes=dict(d['cues'])
    assert set(codes)==set(range(len(r['A']),len(r['A'])+len(p['H']['b'])))
    assert r['A']-r['V']=={q[5] for q in d['pairs'] if q[5] is not None}
    assert all(why!='representative' or (hot and codes123[1:]==[1,1] and 2 not in codes123 and drop in (i,j))
               for i,j,codes123,hot,why,drop in d['pairs'])
    for a in 'BUS':
        assert r['V']<=r[a] and r[a]-r['V']<=set(codes)
    assert all(codes[i]!=0 for i in r['S']-r['V'])
    if full:
        again=decide(p,hw)
        for key in ['pairs','idx','cues']:
            assert again[key]==d[key]
    return Counter(images=1,replayed=int(full),removed=len(r['A']-r['V']),added=len(r['S']-r['V']))


def field(locked,d):
    y=old.historical()[0].tolist()
    c=Counter()
    for source in 'RP':
        pred={a:[] for a in ARMS}
        for i,t,hw,batch in parts(locked,source):
            for q,v in batch:
                c.update(consistency(q,v,hw,i%40==0))
            if t%20:
                continue
            for a in ARMS:
                pred[a].append([len(v['idx'][a]) if a in v['idx'] else len(p[a]['b']) for p,v in batch])
        for a,data in pred.items():
            r=d['field'][source]['scores'][a]
            alt.agreement(data,y,r['all'])
            alt.agreement(data[:30],y[:30],r['first30'])
            alt.agreement(data[30:],y[30:],r['rest94'])
            for j,key in enumerate(NAMES):
                alt.agreement([[v[j]]for v in data],[[v[j]]for v in y],r['camera'][key])
            c['checked_tables']+=6
    return c


def check_box(samples,gt,zone,stats):
    for a,pk in samples.items():
        b=[row[:4] for row in pk['b'] if alt.center(row,zone)]
        tp=alt.matched(alt.edges(b,gt),.5)
        stats[a].update(images=1,truth=len(gt),pred=len(b),box50=tp,ae=abs(len(b)-len(gt)),
                        box50_joint=int(tp==len(b)==len(gt)))


def actual(locked,d):
    c=Counter()
    counted=defaultdict(lambda:defaultdict(Counter))
    for record,raw in zip(parts(locked,'public'),old.labeled_records(locked[0]),strict=True):
        i,_,size,batch=record
        name,r,hw,z,gt,labels=raw
        assert r['i']==i and list(size)==list(hw)
        p,v=batch[0]
        c.update(consistency(p,v,hw,i%40==0))
        if gt is None:
            continue
        s=variants(p,v['idx'])
        check_box(s,gt,z,counted[name])
        if labels is not None and i%20==0:
            obj=[g.polygon(q['segmentation'],hw)for q in labels]
            for model in ('SN','SE','H','X'):
                pack=p[model]
                cuts=[patch for b,patch in zip(pack['b'],pack['m']) if alt.center(b,z)]
                coco=alt.mask_sample(cuts,labels,hw)
                fast=g.overlaps([g.blob(t,hw) for t in cuts],obj)
                assert np.allclose(coco,fast,rtol=1e-10,atol=1e-12)
                for at in (.50,.75):
                    assert alt.matched(coco,at)==len(g.match(fast,at))
                c['mask_image_arms']+=1
    for k,per in counted.items():
        for a,vals in per.items():
            assert all(n==d['public']['photos'][k][a][m] for m,n in vals.items())
            c['checked_public_image_arms']+=vals['images']
    return c


def unroll(patch,hw,begin=0):
    full=np.zeros(hw,np.uint8)
    x,y,w,h,s=patch
    if w:
        full[y+begin:y+begin+h,x:x+w]=vm.unpack(patch)
    return full


def challenge(locked,d):
    """Independent area accounting from full COCO masks on all boundary and strip images."""
    from registry import get_refs
    from pycocotools import mask as coco
    photos=public_rows()
    gt=get_refs(photos[:1818])
    other=inventory()
    ext=references(other)
    tally=Counter()
    area=Counter()
    def count(tag,r,hw,refs,vis,p,d,sample,ideal=None):
        entries=refs.get((r['source'],r['key']))
        if entries is None:
            return
        h,w=hw
        chosen=[]
        for a in entries['items']:
            x,y,ww,hh=a['bbox']
            if not alt.center((x,y,x+ww,y+hh),entries['zone']):
                continue
            mask=coco.merge(coco.frPyObjects(a['segmentation'],h,w))
            before=int(coco.area(mask))
            shown=vis*coco.decode(mask)
            visible=int(shown.sum(dtype=np.int64))
            area[tag]+=int(before<=4*visible<=3*before)
            if ideal is not None:
                exact=int((ideal*coco.decode(mask)).sum(dtype=np.int64))
                tally['ties_affected_targets']+=int(exact!=visible)
                tally['ties_affected_eligibility']+=int((before<=4*visible<=3*before)!=(before<=4*exact<=3*before))
                tally['ideal_strip_partial']+=int(before<=4*exact<=3*before)
            if sample:
                chosen.append(shown)
        if sample:
            for a in ('V','S'):
                masks=variants(p,d['idx'])[a]
                offset=r['crop'][0] if tag=='edge' else 0
                candidates=[unroll(m,hw,offset)*vis for b,m in zip(masks['b'],masks['m'],strict=True)
                            if tag=='edge' or alt.center(b,entries['zone'])]
                arrays=[[coco.encode(np.asfortranarray(m.astype(np.uint8))) for m in q] for q in (candidates,chosen)]
                if all(arrays):
                    scores=coco.iou(*arrays,[0]*len(chosen))
                    by_mask=[]
                    for arr in (candidates,chosen):
                        patches=[]
                        for z in arr:
                            x,y,ww,hh,_=vm.pack(z)
                            patches.append(g.Patch(x,y,z[y:y+hh,x:x+ww]))
                        by_mask.append(patches)
                    alt_matrix=g.overlaps(*by_mask)
                    assert np.allclose(scores,alt_matrix,atol=1e-10)
                tally['covered_mask_arms']+=1
    for i,key,hw,batch in parts(locked,'strips'):
        p,v=batch[0]
        tally.update(consistency(p,v,hw,i%40==0))
        w=hw[1]
        # Integer rule, with explicit tie audit. Only exact boundary centres
        # need the float64 rounding used by the frozen detector input.
        cols=np.arange(w,dtype=np.int64)*2+1
        vis=np.ones(w,np.uint8)
        ties=[]
        for j in range(1,6):
            dist=np.abs(24*cols-8*j*w)
            vis[dist<w]=0
            ties.extend((j,int(x)) for x in np.flatnonzero(dist==w))
        ideal=vis.copy()
        for j,x in ties:
            if abs((x+.5)/w-j/6)<1/48:
                vis[x]=0
        tally['tie_columns_different']+=int(np.count_nonzero(ideal!=vis))
        from records import visible as detector_visibility
        assert np.array_equal(vis,detector_visibility(w))
        count('strips',photos[key],hw,gt,vis[None,:],p,v,i%40==0,ideal[None,:])
    for i,(r,row) in enumerate(zip(other,edge_rows(),strict=True)):
        a,b=r['crop']
        vis=np.zeros((720,1),np.uint8)
        vis[a:b]=1
        for tag,h in [('whole',720),('cut',b-a)]:
            p,v=row[tag]['p'],row[tag]['d']
            tally.update(consistency(p,v,(h,1280),i%40==0))
        count('edge',r,(720,1280),ext,vis,p,v,i%40==0)
    for tag,arm in [('strips',d['public']['controlled']),('edge',d['extra']['camera_boundary'])]:
        assert all(area[tag]==arm['pool'][a]['partial'] for a in ARMS),(tag,area,arm['pool']['A']['partial'])
        tally[tag+'_visible_targets']=area[tag]
    for source in ['points','road']:
        for i,_,hw,views in parts(locked,source):
            for p,v in views:
                tally.update(consistency(p,v,hw,i%40==0))
    return tally


def main():
    locked=after_lock()
    guarded()
    d=read(R/'metrics.json')
    assert d['seals']['resolved']==locked[2].digest and d['extra']['seal']==sha(CACHE/'edge.json')
    assert gates(d['field'],d['position'],d['public'])==d['checks']
    c=field(locked,d)
    print('counts checked',c['checked_tables'],flush=True)
    c.update(actual(locked,d))
    print('photo arms checked',c['checked_public_image_arms'],flush=True)
    c.update(challenge(locked,d))
    assert c['images']==sum(n*(3 if k in ('R','P','points') else 1)for k,n in d['rows'].items())+512
    export(R/'checks.json',dict(metrics_sha256=sha(R/'metrics.json'),checks=c))
    print(dict(c),flush=True)


if __name__=='__main__':
    main()
