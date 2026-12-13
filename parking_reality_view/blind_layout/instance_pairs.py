"""Check image evidence under active location links after the inference was sealed.

All evaluation uses public annotations only. A car on each image does not
establish shared identity, parking, or even simultaneity.
"""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import numpy as np
from storage import ROOT,read,save,sha,code
from count_trial import source,edge_set
from field_fit import REPORTS
from field_score import load, match
from instance_audit import annotated,allowed,DEFAULT
from parking_infer import box_iou,one_to_one,observe


def indicators(boxes, region):
    if region is None:
        return [None]*len(boxes)
    area,labels=region
    ids=np.where(allowed(boxes,area,'center'))[0]
    truth=labels[allowed(labels,area,'center')]
    sims=box_iou(boxes[ids,None],truth[None])
    ip,jp=one_to_one((sims>=.5)*(min(sims.shape)+1+sims))
    matched=dict(zip(ids[ip],jp,strict=True))
    status=[None for _ in boxes]
    for i in ids:
        status[i]=(i in matched, truth[matched[i]] if i in matched else None)
    return status


def within(box,patch):
    if box is None or patch is None:
        return False
    mid=(box[:2]+box[2:])/2
    return bool(((mid>=patch[:2])&(mid<=patch[:2]+patch[2:])).all())


def score(obs,coords,patches,refs,states):
    findings={}
    for key in obs:
        view=key[0]
        boxes=np.array(obs[key]['boxes'],float).reshape(-1,6)[:,:4]
        tag=indicators(boxes,refs.get(key))
        for i,k in observe(boxes,coords[view]):
            val=tag[k]
            target=states[view].get(i)
            patch=patches[view].get(target)
            findings[key,i]=dict(code=target,visible=val is not None,
                matched=val is not None and val[0],center=within(boxes[k],patch),
                human_center=val is not None and within(val[1],patch))
    return findings


def inspect(cases,trace,labels):
    result=defaultdict(Counter)
    endpoints=set()
    for key in cases:
        endpoints.update(key)
        marks=[trace[t] for t in key]
        ids=[r['code'] for r in marks]
        if None in ids:
            category='unknown_location'
        elif ids[0]!=ids[1]:
            category='different_location'
        else:
            values=[labels[k][ids[0]] for k,_ in key]
            category=('both_empty','inconsistent','both_occupied')[sum(values)]
        for scope in ('all',category):
            tab=result[scope]
            tab['n']+=1
            tab['both_within_annotation']+=int(all(t['visible'] for t in marks))
            tab['both_matched_cars']+=int(all(t['matched'] for t in marks))
            tab['both_detection_centers_in_patch']+=int(all(t['center'] for t in marks))
            tab['both_car_centers_in_patch']+=int(all(t['human_center'] for t in marks))
            tab['both_centers_and_cars']+=int(all(t['center'] and t['human_center'] for t in marks))
            tab['time_equal_minute']+=int(key[0][0][2]==key[1][0][2])
    return dict(unrepeated_endpoints=len(endpoints),unique_picture_pairs=len({(p[0],q[0]) for p,q in cases}),
                repeated=sum(cases.values()),by_type=dict(result))


def main(directory):
    path=ROOT/'ordinary-private.json'
    assert sha(path)==read(ROOT/'ordinary-seal.json')['sealed']
    assert read(ROOT/'verification.json')['compared']==sha(ROOT/'counts.json')
    table=source('ordinary')[0]
    prepared=read(path)
    raw,raw_hash=source('original')
    patches,labels=load()
    methods=('base','bottom_plane')
    sets=defaultdict(Counter)
    needed=set()
    for entry,original in zip(prepared['table'],table['table'],strict=True):
        keys={c:(c,original['day'],m) for c,m in zip(original['cameras'],original['minutes'],strict=True)}
        if any(k not in labels for k in keys.values()):
            continue
        baseline,updated=[edge_set(entry[m]['edges']) for m in methods]
        assert baseline<=updated
        for pair in updated:
            key=tuple((keys[c],i) for c,i in pair)
            sets['base' if pair in baseline else 'additional'][key]+=1
            needed.update(t[0] for t in key)
    # A link added in one camera combination might already be present in another.
    additional_global={k:v for k,v in sets['additional'].items() if k not in sets['base']}
    sets['additional_not_seen_in_any_baseline']=additional_global
    bycamera={int(k):np.array(v) for k,v in prepared['positions'].items()}
    states={c:match(bycamera[c],area)[0] for c,area in patches.items()}
    obs={(r['cam'],r['day'],r['minute']):r for r in raw}
    testing=sorted({r['day'] for r in raw})[15:]
    assert len(testing)==8 and needed<=obs.keys() and all(day in testing for _,day,t in needed)
    annotations={}
    proof=read(REPORTS/'clock-geometry'/'metrics'/'instance.json')
    for c in sorted(patches):
        ref,h=annotated(directory,c)
        assert h==proof['hashes'][str(c)]
        annotations.update(ref)
    trace=score({k:obs[k] for k in needed},bycamera,patches,annotations,states)
    out={k:inspect(v,trace,labels) for k,v in sets.items()}
    extra=out['additional']
    assert extra['by_type']['all']['n']==read(ROOT/'verification.json')['checks']['ordinary'][
           'bottom_plane']['unrepeated_picture_location_pairs']
    print(extra,flush=True)
    save(ROOT/'paired-boxes.json',dict(links=out,unique_photos=len(needed),
             archived=sha(path),detections=raw_hash,program=code('instance_pairs.py')))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    parser=argparse.ArgumentParser()
    parser.add_argument('--meta',type=Path,default=DEFAULT.parent)
    main(parser.parse_args().meta)
