"""Post-hoc diagnosis using the annotated pairs and the exact simulator transform.

This module only reads predictions and ground truth after verification.
It never outputs a calibrated model for the estimator.
"""
from collections import Counter
from itertools import combinations
import numpy as np
from layout import PAIRS, SHAPE, match, array, normalize, quads, project, cover, SUPPORT, MIN_AREA
from storage import ROOT, read, save, code
from measure import seal, percentiles
from fit_only import BLIND
from make_views import REFERENCE, load


def cyclic(corners):
    t=tuple(corners)
    return min(t[i:]+t[:i] for i in range(4))


def named_seeds(x,names):
    pts,order=normalize(x)
    ids=np.asarray(names)[order]
    return {cyclic(ids[u].tolist()) for u in quads(pts)}


def camera_error(pointlist,ground,ids,perfect_ids,m):
    lookup=dict(zip(perfect_ids,ground))
    p=array(pointlist)
    t=array([lookup[v] for v in ids])
    source=project(np.linalg.inv(m),p)
    ideal=project(np.linalg.inv(m),t)
    return (np.linalg.norm(p-t,axis=1).tolist(),
            np.linalg.norm(source-ideal,axis=1).tolist())


def diagnose(cases):
    stat=Counter()
    pixel,meters,transfer=[],[],[]
    opportunities=Counter()
    for xyz,refs,true_to_screen,ideal,ideal_ids in cases:
        ids=refs['ids']
        for c,m in enumerate(true_to_screen):
            p,g=camera_error(xyz[c],ideal[c],ids[c],ideal_ids[c],np.array(m))
            pixel.extend(p)
            meters.extend(g)
        for a,b in PAIRS:
            stat['camera_pairs']+=1
            left,right=map(array,(xyz[a],xyz[b]))
            true=set(ids[a]) & set(ids[b])
            h=np.array(true_to_screen[b]) @ np.linalg.inv(np.array(true_to_screen[a]))
            allpairs=match(h,left,right)
            valid=[(i,j) for i,j in allpairs if ids[a][i]==ids[b][j]]
            stat['shared']+=len(true)
            stat['pass_known_transform']+=len(valid)
            stat['different_known_transform']+=len(allpairs)-len(valid)
            if true:
                ix,iy=([ids[z].index(v) for v in sorted(true)] for z in (a,b))
                pa,pb=left[ix],right[iy]
                for t,x,y in ((h,pa,pb),(np.linalg.inv(h),pb,pa)):
                    transfer.extend(np.linalg.norm(project(t,x)-y,axis=1).tolist())
            if len(true)<SUPPORT:
                continue
            stat['enough_shared']+=1
            if len(valid)>=SUPPORT:
                stat['enough_with_oracle']+=1
                if min(cover(left,right,valid))>=MIN_AREA:
                    stat['also_area_with_oracle']+=1
            seeds=named_seeds(left,ids[a]) & named_seeds(right,ids[b])
            two=any(not set(u).intersection(v) for u,v in combinations(seeds,2))
            stat['at_least_one_quad']+=int(bool(seeds))
            stat['two_disjoint_quads']+=int(two)
            n=min(5,len(seeds))
            opportunities[str(n)]+=1
            if two and len(valid)>=SUPPORT and min(cover(left,right,valid))>=MIN_AREA:
                stat['coexist']+=1
    return dict(totals=dict(stat),shared_quads_cap_5=dict(opportunities),pixel_offset=percentiles(pixel),
            offset_on_known_ground_m=percentiles(meters),known_transform_pair_residual_px=percentiles(transfer))


def run():
    lock=seal()
    xs=load(BLIND)
    ys=load(REFERENCE)
    ideal={v['clip']:k for k,v in ys.items() if v['mode']=='ideal' and not v['dynamic']}
    cases={}
    for k,v in ys.items():
        if v['dynamic']:
            continue
        other=ideal[v['clip']]
        cases.setdefault(v['mode'],[]).append((xs[k][0],v['frames'][0],v['matrices'],
                   xs[other][0],ys[other]['frames'][0]['ids']))
    result={k:diagnose(v) for k,v in cases.items()}
    for k,v in result.items():
        print(k,v['totals'],v['offset_on_known_ground_m'])
    save(ROOT/'diagnosis.json',dict(condition=result,source=lock['outputs'],eval_only=True,
                                     code=code('oracle.py')))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    run()
