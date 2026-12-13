"""Where official occupied places disappear in a locked CNRPark-EXT picture stream."""
from collections import Counter, defaultdict
import sys
import numpy as np

from frozen import checked, HERE, OLD, OUT, MANIFEST, read, save, sha
sys.path.insert(0,str(HERE.parent/'clock_geometry'))
from align import one_to_one
from decomposition import facts
from parking_refs import load
from parking_infer import box_iou, FEATURES, observe


def classify(positive,patch,anchors,boxes,assigned,mapped):
    """One disjoint reason per lost occupied location; do not infer a cause of physical absence."""
    inv={v:i for i,v in mapped.items()}
    used=dict(assigned)
    touched={mapped[i] for i in used if i in mapped}
    by_box={j:i for i,j in assigned}
    if len(used)!=len(assigned) or len(by_box)!=len(used):raise ValueError('Duplicate observation')
    keys=list(patch)
    refs=np.asarray([patch[k] for k in keys],float).reshape(-1,4)
    a=np.asarray(anchors,float).reshape(-1,4)
    b=np.asarray(boxes,float).reshape(-1,4)
    iou=box_iou(a[:,None,:],b[None,:,:])
    def hits(p):
        pt=(p[:,:2]+p[:,2:])/2
        offset=(pt[None,:,:]-refs[:,None,:2])/refs[:,None,2:]
        allowed=((offset>=0)&(offset<=1)).all(2)
        s=one_to_one(np.where(allowed,min(allowed.shape)+1-np.linalg.norm(offset-.5,axis=2),0))
        return allowed,{keys[i]:j for i,j in zip(*s)}
    ok,raw=hits(b)
    ac,_=hits(a)
    index={v:i for i,v in enumerate(keys)}
    diagnostics=Counter(visible=len(keys),occupied=len(positive),vacant=len(keys)-len(positive),
                  raw_center_reaches=len(set(raw)&positive),raw_center_on_vacant=len(set(raw)-positive),
                  extra=len(touched-positive),hit=len(touched&positive),lost=len(positive-touched),
                  ambiguous_patches=int((ok.sum(1)>1).sum()),centers_in_two_patches=int((ok.sum(0)>1).sum()))
    missed=positive-touched
    details={}
    for loc in missed:
        i=index[loc]
        target=inv.get(loc)
        z=set(np.flatnonzero(ok[i]))
        if target is None:
            cause='anchor_unmapped_overlap' if ac[i].any() else 'no_representative_center'
        elif (iou[target]>=.5).any():
            assert all(t in by_box for t in np.flatnonzero(iou[target]>=.5))
            cause='eligible_box_taken'
        elif not z:
            cause='no_center_no_eligible_box'
        elif not any(j not in by_box for j in z):
            cause='center_used_elsewhere'
        else:
            cause='unused_center_below_iou'
        taken=[by_box[j] for j in z if j in by_box]
        evidence=Counter({cause:1})
        if z:
            evidence.update(some_center=1,one_to_one_center=int(loc in raw),
                    some_ambiguous_center=int(any(ok[:,j].sum()>1 for j in z)),
                    some_center_unused=int(any(j not in by_box for j in z)),
                    used_unmapped=int(any(k not in mapped for k in taken)),
                    used_other_code=int(any(k in mapped and mapped[k]!=loc for k in taken)))
        if target is not None and len(z)==1:
            j=next(iter(z))
            if ok[:,j].sum()==1:
                evidence['sole_center_with_anchor']+=1
                if j not in by_box:evidence['sole_center_unused_with_anchor']+=1
        if target is None:evidence['missing_anchor']+=1
        details[loc]=evidence
    return diagnostics,details,touched


def run():
    checked()
    data,labels,mapper=facts()
    stamps=read(OLD/'parking-seal.json')
    if sha(OLD/FEATURES)!=stamps['detector']:raise ValueError('Detector modified')
    patches,_=load()
    raw={(r['cam'],r['day'],r['minute']):np.array(r['boxes']).reshape(-1,6)[:,:4] for r in read(OLD/FEATURES)}
    records={}
    skip=0
    counts=defaultdict(Counter)
    freq=Counter()
    for cn,cam in data['cameras'].items():
        c=int(cn)
        a=np.asarray(cam['centers'])
        for frame in cam['frames']:
            if frame['day'] not in data['test_days']:continue
            key=c,frame['day'],frame['minute']
            if key not in labels:
                skip+=1
                continue
            assert observe(raw[key],a)==frame['hits']
            known={k for k,on in labels[key].items() if on}
            stats,loss,active=classify(known,patches[c],a,raw[key],frame['hits'],mapper[c])
            records[key]=(stats,loss,active&known)
            full=Counter(stats)
            full['image_count']+=1
            for z in loss.values():full.update(z)
            for scope in ('distinct_images','camera_'+cn):
                counts[scope].update(full)
    table=read(OLD/'three-local.json')['table']
    for item in table:
        keys=[(c,item['day'],t) for c,t in zip(item['cameras'],item['minutes'],strict=True)]
        if not all(k in records for k in keys):continue
        covered=set().union(*(records[k][2] for k in keys))
        for key in keys:
            freq[key]+=1
            stat,miss,_=records[key]
            counts['triple_views'].update(stat)
            for k,v in miss.items():
                counts['triple_views'].update(v)
                counts['peer_covered' if k in covered else 'peer_did_not_cover'].update(v)
    expected=read(OUT/'public.json')
    if expected['locked']!=read(OUT/MANIFEST)['public']:raise ValueError('Mismatched locks')
    co=expected['scored']['all']['terms']
    assert co['missed_view_occurrences']==counts['triple_views']['lost']
    assert co['extra_view_occurrences']==counts['triple_views']['extra']
    for key,stat in counts.items():
        parts=('no_representative_center','anchor_unmapped_overlap','eligible_box_taken',
               'no_center_no_eligible_box','center_used_elsewhere','unused_center_below_iou')
        total=sum(stat[j] for j in parts)
        if key in ('peer_covered','peer_did_not_cover'):
            covered=co['peer_covers_missing_view']
            assert total==(covered if key=='peer_covered' else co['missed_view_occurrences']-covered)
        else:
            assert total==stat['lost']==stat['occupied']-stat['hit']
        stat['classified_losses']=total
    result=dict(source=stamps['detector'],program=sha(HERE/'patch_loss.py'),missing_images=skip,
        labeled_images=len(records),images_in_scored_triples=len(freq),view_occurrences=sum(freq.values()),
        counts={k:dict(v) for k,v in counts.items()})
    save(OUT/'coverage.json',result)
    print('Distinct photos',len(records),skip,'in triples',len(freq))
    for scope in ('distinct_images','triple_views'):
        print(scope,counts[scope])


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    run()
