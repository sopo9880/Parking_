"""Post hoc pairing of frozen predictions. Do not fit, crop or run a detector here."""
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import zipfile

import numpy as np

from blind import motion
from crop import TICKS, links, reference, METHODS
from datasets import asset
from epfl import rare
from epfl_crop import METHODS as EPFL_METHODS
from transfer import ROOT, checksum, dump


def saved(name):
    return json.loads((ROOT/(name+'.json')).read_bytes())


def public():
    seal=saved('epfl-seal')
    assert checksum(ROOT/'epfl-rois-local.json')==seal['decisions']
    assert checksum(ROOT/'epfl-detections-local.json')==seal['detections']
    decisions=saved('epfl-rois-local')
    cache=saved('epfl-detections-local')
    stats={}
    recovered={m:set() for m in EPFL_METHODS[1:]}
    for name in EPFL_METHODS[1:]:
        stats[name]={str(c):Counter() for c in range(6)}
    with zipfile.ZipFile(asset('multiclass_ground_truth.zip')) as labels:
        names=set(labels.namelist())
        for j in range(6):
            examples=[]
            for t in range(1,243):
                f=f'bounding_boxes_EPFL_cross/gt_files242_car/visible_frame/det_frame{t}_cam{j}.txt'
                examples.append(np.loadtxt(BytesIO(labels.read(f)),ndmin=2) if f in names else np.zeros((0,4)))
            for k,b in enumerate(examples[121:]):
                target=np.column_stack((b,np.ones(len(b)),np.full(len(b),2)))
                sparse=rare(b,examples[:121])
                full=np.array(cache[f'{j}:{k}:-1']).reshape(-1,6)
                good=links(target,full)
                for i in range(6):
                    if i==j:continue
                    for idx,method in enumerate(EPFL_METHODS[1:],start=1):
                        win=decisions[f'{i}-{j}'][k][idx]
                        assert win!=-1
                        crop=np.array(cache[f'{j}:{k}:{win}']).reshape(-1,6)
                        combined=links(target,np.concatenate((full,crop)))
                        extra=int(combined.sum()-good.sum())
                        # Leave the full-image assignment unchanged in this second diagnostic.
                        residual=links(target[~good],crop)
                        assert 0<=residual.sum()<=extra<=len(crop)
                        recovered[method].update((j,k,int(idx)) for idx in np.flatnonzero(~good)[residual])
                        stats[method][str(j)].update(n=len(b),base=int(good.sum()),extra=extra,
                                added_boxes=len(crop),unmatched_increment=len(crop)-extra,
                                residual_hit=int(residual.sum()),rare_misses=int(sparse[~good].sum()),
                                rare_recovered=int(residual[sparse[~good]].sum()))
    for name,r in stats.items():
        total=Counter()
        for values in r.values():total.update(values)
        total['distinct_recovered_annotations']=len(recovered[name])
        r['all']=total
    return stats


def field(folder):
    assert checksum(folder/'detections.jsonl')==saved('field')['inputs']['detections.jsonl']
    with (folder/'detections.jsonl').open(encoding='utf8') as f:obs=dict(map(json.loads,f))
    pred=saved('crop-local')
    assert checksum(ROOT/'roi-local.npy')==saved('crop')['decision_hash']
    rois=np.load(ROOT/'roi-local.npy')
    full={int(t):np.array(v).reshape(-1,6) for t,v in pred['full'].items()}
    times={}
    groups={}
    for row,t in enumerate(TICKS):
        move=reference(full[t-10],full[t])
        seen=bool(len(motion(obs,t-10,0)))
        for subset,key in [(times,str((t-6620)//600)),(groups,'previous' if seen else 'absent')]:
            rec=subset.setdefault(key,Counter())
            rec.update(frames=1,positions=len(move))
            for idx,method in enumerate(METHODS[:3]):
                assert 0<=rois[row,idx]<104
                boxes=np.array(pred[method][str(t)]).reshape(-1,6)
                matched=links(full[t],boxes)
                rec[method]+=int(matched[move].sum())
                rec[method+'_unmatched']+=len(boxes)-int(matched.sum())
                if method=='B' and not seen:assert rois[row,0]==rois[row,idx]
    summary=saved('crop')['same_frame']
    for subset in (times,groups):
        for m in METHODS[:3]:
            assert sum(r[m] for r in subset.values())==summary[m]['matched']
            assert sum(r[m+'_unmatched'] for r in subset.values())==summary[m]['unmatched']
    return dict(by_prior=groups,minutes=times)


if __name__=='__main__':
    import sys
    result={'epfl':public(),'field':field(Path(sys.argv[1]))}
    dump('complement.json',result)
    print('epfl incremental associations',[(m,r['all']) for m,r in result['epfl'].items()])
    print('field previous motion available vs absent',result['field']['by_prior'])
