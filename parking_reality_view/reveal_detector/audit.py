"""Second implementation: source projection check, independent partitions and sparse graph audit."""
from collections import defaultdict, Counter
from pathlib import Path
import json
import re
import tarfile
from time import perf_counter

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from common import LAB,load_split,require,read,code,fixed,sha,sig,save,dump,group
from inputs import archive
from measures import GROUPS,LOC,CHANGE,intervals,gates
from predict import verify,packet
from associate import decide,json_arrays


def check_source(labels,data):
    """Read original archive arrays without using the scoring label extractor."""
    wanted=defaultdict(set)
    for p in data['test']:
        for uid in p:
            wanted[data['frames'][str(uid)]['cam']].add(uid)
    boxes=frames=0
    checks=read(LAB/'split.json')['hash']
    for k,ids in wanted.items():
        with tarfile.open(fixed(archive(k),checks[k])) as z:
            entries=[m for m in z.getmembers() if m.isfile() and m.name.endswith('.json')]
            require(len(entries)==1,'archive format')
            payload=z.extractfile(entries[0]).read()
        slots=defaultdict(list)
        regions={}
        # COCO records here are flat objects; nested arrays include no objects.
        for obj in re.finditer(rb'\{[^{}]*\}',payload):
            b=obj.group()
            if b'"image_id"' in b:
                m=re.search(rb'"image_id"\s*:\s*(\d+)',b)
                require(m is not None,'image ID format')
                j=int(m[1])
                if j in ids:
                    car=json.loads(b)
                    slots[j].append(car['bbox']+[car.get('car_id'),car['area']])
            elif b'"annotationsRectangle"' in b:
                img=json.loads(b)
                if img['id'] in ids:
                    regions[img['id']]=img['annotationsRectangle']
        del payload
        for j in ids:
            require(labels[str(j)]==dict(zone=regions[j],cars=slots[j]), 'wrong raw annotation')
            boxes+=len(slots[j])
            frames+=1
    return dict(frames=frames,cars=boxes)


def convert(r):
    ids=[b[4] for b in r['cars']]
    ok=all(type(t) is int and t>0 for t in ids) and len(ids)==len(set(ids))
    inside=[]
    x,y,w,h=r['zone']
    for a,b,u,v,car,area in r['cars']:
        if 2*x<=2*a+u<=2*(x+w) and 2*y<=2*b+v<=2*(y+h):
            inside.append((car,[a,b,a+u,b+v]))
    return inside,set(ids),ok


def size(mat):
    if not mat.any():
        return 0
    out=maximum_bipartite_matching(csr_matrix(mat),perm_type='column')
    return int(np.sum(out>=0))


def graph(a,b):
    """No use of the primary implementation's IoU, center window or assignment routines."""
    aa=np.asarray(a,dtype=np.float64).reshape(-1,4)
    bb=np.asarray(b,dtype=np.float64).reshape(-1,4)
    x,y,r,t=aa.T
    i,j,u,v=bb.T
    iw=(np.minimum.outer(r,u)-np.maximum.outer(x,i)).clip(min=0)
    ih=(np.minimum.outer(t,v)-np.maximum.outer(y,j)).clip(min=0)
    inter=iw*ih
    union=np.add.outer((r-x)*(t-y),(u-i)*(v-j))-inter
    return inter,union


def check_counts(arms,reference,zone,original,details):
    x,y,w,h=zone
    region=np.array([x,y,x+w,y+h])*2
    for k,proposals in arms.items():
        a=np.array(proposals,dtype=float).reshape(-1,4)
        sum_c=a[:,:2]+a[:,2:]
        ok=np.all((sum_c>=region[:2])&(sum_c<=region[2:]),axis=1)
        a=a[ok]
        inter,union=graph(a,reference)
        record=original[k]
        # Reproduce documented floating-point boundaries; no IoU tolerance added.
        audit=(len(a),len(reference),size(inter/union>=.50),size(inter/union>=.75))
        require(tuple(record[n] for n in ('pred','gt','hit','tight'))==audit,'sparse check '+k)
        details['fields']+=4
        details['tables']+=1
        details['graphs']+=2


def verify_saved(i,row,pair,old,new,cut,counter):
    require(row['decisions']==json_arrays(decide(row['raw'],cut)), 'threshold application changed')
    past,past_ids,ok0=convert(old)
    cur,cur_ids,ok1=convert(new)
    valid=ok0 and ok1
    require(pair['counts']['valid']==int(valid),'ID policy')
    counter['valid']+=int(valid)
    counter['windows']+=1
    d=row['decisions']
    require(set(d['loc'])==set(LOC),'location arms')
    truth=[b for _,b in cur]
    check_counts(d['loc'],truth,new['zone'],pair['loc'],counter)
    if valid:
        for op,targets,other,zone in [('in',cur,past_ids,new['zone']),('out',past,cur_ids,old['zone'])]:
            ref=[b for k,b in targets if k not in other]
            require(set(d[op])==set(CHANGE),'event arms')
            check_counts(d[op],ref,zone,pair[op],counter)
            # Recovery and false alarm partitions must not add or drop cases.
            for mode in CHANGE:
                r=pair[op][mode]
                require(r['duplicate']+r['other']+r['false_persistent']==r['pred']-r['hit'],'event errors')
                require(r['open_gt']+r['replacement_gt']==r['gt'] and
                        r['open_hit']+r['replacement_hit']==r['hit'],'replacement partition')
                counter['identities']+=3
    for k in ('A','L'):
        require(d['loc'][k][:len(d['loc']['I'])]==d['loc']['I'], 'location must be append only')
        a=pair['loc'][k]
        require(a['newly_matched']-a['displaced']==a['gain'] and a['gain']<=a['add'],'augmentation')
        counter['identities']+=2
    if 'stress' in row:
        stripe=row['stress']
        require(stripe['decisions']==json_arrays(decide(stripe['raw'],cut)),'stress decisions')
        check_counts(stripe['decisions']['in'],truth,new['zone'],pair['stripe'],counter)
        counter['stress']+=1
        for arm in CHANGE:
            x=pair['stripe'][arm]
            for a in ('gt','hit'):
                require(x[a]==sum(x[n+'_'+a] for n in ('hidden','partial','edge','untouched')),
                        'occlusion buckets')
                counter['identities']+=1


def run():
    start=perf_counter()
    verify('test')
    m=read(LAB/'metrics.json')
    proof=m['proof']
    require(proof['predictions']==sha(LAB/'test-seal.json') and
            proof['thresholds']==sha(LAB/'calibration.json') and proof['code']==code(proof['code']),
            'score inputs drifted')
    cut=read(LAB/'calibration.json')['cut']
    data=load_split()
    labels=read(fixed(LAB/'test-labels-private.json',proof['labels']))
    source=check_source(labels,data)
    print('archive labels re-read',source,flush=True)
    scores=read(fixed(LAB/'scores-private.json',proof['rows']))
    require(len(scores)==len(data['test']), 'missing scores')
    checks=Counter()
    merged=defaultdict(Counter)
    for i,((u,v),pair) in enumerate(zip(data['test'],scores,strict=True)):
        rec=read(packet('test',i))
        verify_saved(i,rec,pair,labels[str(u)],labels[str(v)],cut,checks)
        key=group(data['frames'][str(v)]['cam'])
        for op in ('loc','in','out','stripe'):
            for mode,r in pair.get(op,{}).items():
                merged[key,op,mode].update(r)
        if (i+1)%500==0:
            print('independent',i+1,'seconds',round(perf_counter()-start,1),flush=True)
    for (g,op,mode),c in merged.items():
        reference=m['stress'][g][mode] if op=='stripe' else m['groups'][g][op][mode]
        require(dict(c)==reference,'aggregate differs')
        checks['aggregate_fields']+=len(c)
    require(intervals(m['day_totals'])==m['ci'] and gates(m['groups'],m['ci'])==m['gate'],'gates')
    proof=dict(checks=dict(checks),source=source,differences=0,metrics=sha(LAB/'metrics.json'),
               algorithm='sparse-maximum-cardinality',code=sha(__file__))
    save(LAB/'audit.json',proof,True)
    print('completed',proof,'seconds',round(perf_counter()-start,2),flush=True)


if __name__=='__main__':
    run()
