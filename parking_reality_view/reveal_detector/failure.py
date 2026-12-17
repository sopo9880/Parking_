"""After scoring: fixed-criterion error decomposition and oracle coverage, no changes to X."""
from collections import Counter,defaultdict
import numpy as np
from common import LAB,CNR,require,read,save,sha,code
from inputs import images,raw,records
from associate import truth,window,match,overlap,rects
from audit import graph,size,check_source
from exchange import DIR,packet,lock,exchange_truth,new_records


def in_window(rows,z0,z1):
    a=np.array(rows,float).reshape(-1,8)
    return a[window(a[:,:4],z0)&window(a[:,4:],z1)]


def visible(row):
    b,ids,ok,_=truth(row)
    require(ok,'invalid local IDs')
    mask=window(b,row['zone'])
    return b[mask],np.asarray(ids,dtype=int)[mask]


def matrix(a,b):
    return np.minimum(overlap(a[:,:4],b[:,:4]),overlap(a[:,4:],b[:,4:]))


def attribution(a,b,stored,cut):
    left,right=stored['inputs']
    x,y=rects(left['boxes']),rects(right['boxes'])
    z0,z1=a['zone'],b['zone']
    candidates=match(overlap(y,x),cut['B'])
    all_pairs=in_window([list(x[j])+list(y[i]) for i,j in candidates.items()],z0,z1)
    ta,tb=visible(a),visible(b)
    gone=new_records(a,b)[0]
    new=new_records(b,a)[0]
    gt=exchange_truth(gone,new)
    arms=stored['choices']['swap']
    witnesses=in_window(arms['X'],z0,z1)
    either=in_window(arms['T1'],z0,z1)
    options=matrix(witnesses,gt)
    links=match(options,.50)
    aa=overlap(witnesses[:,:4],ta[0])>=.5
    bb=overlap(witnesses[:,4:],tb[0])>=.5
    absent=overlap(witnesses[:,:4],gone)>=.5
    fresh=overlap(witnesses[:,4:],new)>=.5
    fp=Counter()
    for i in range(len(witnesses)):
        if i in links:
            continue
        if (options[i]>=.5).any():
            fp['competing']+=1
        elif set(ta[1][aa[i]])&set(tb[1][bb[i]]):
            fp['same_id']+=1
        elif absent[i].any() and fresh[i].any():
            fp['not_paired']+=1
        elif absent[i].any():
            fp['only_gone']+=1
        elif fresh[i].any():
            fp['only_new']+=1
        elif not aa[i].any() or not bb[i].any():
            fp['uncovered_end']+=1
        else:
            fp['different_retained']+=1
    # Per-reference opportunities ignore mutual contention. The exact upper bound does not.
    x0=x[window(x,z0)]
    y0=y[window(y,z1)]
    feasible=(overlap(x0,gt[:,:4])>=.5).any(0)&(overlap(y0,gt[:,4:])>=.5).any(0)
    possible=matrix(all_pairs,gt)
    single=matrix(either,gt)
    linked=(possible>=.5).any(0)
    one=(single>=.5).any(0)
    both=(options>=.5).any(0)
    require((~both|one).all() and (~one|linked).all() and (~linked|feasible).all(),'nested evidence')
    miss=Counter()
    hit=set(links.values())
    for j in range(len(gt)):
        if j in hit:
            continue
        if not feasible[j]:
            miss['no_detection']+=1
        elif not linked[j]:
            miss['not_linked']+=1
        elif not one[j]:
            miss['silent']+=1
        elif not both[j]:
            miss['one_way']+=1
        else:
            miss['competing']+=1
    maximum=len(match(possible,.5))
    ia,ua=graph(all_pairs[:,:4],gt[:,:4])
    ib,ub=graph(all_pairs[:,4:],gt[:,4:])
    require(maximum==size((ia/ua>=.5)&(ib/ub>=.5)),'upper bound audit')
    totals=Counter(gt=len(gt),pred=len(witnesses),hit=len(links),max_linked=maximum,
                   linked_proposals=len(all_pairs),windows=1,
                   with_reference=int(len(gt)>0),with_proposal=int(len(witnesses)>0),
                   with_false=int(bool(fp)),without_reference_false=sum(fp.values()) if not len(gt) else 0)
    require(sum(miss.values())==totals['gt']-totals['hit'] and
            sum(fp.values())==totals['pred']-totals['hit'],'partition')
    return {'counts':totals,'false':fp,'miss':miss}


def combine(rows):
    out={k:Counter() for k in ('counts','false','miss')}
    for r in rows:
        for k in out:
            out[k].update(r[k])
    return out


def main():
    data=read(DIR/'roster-private.json')
    primary=read(DIR/'summary.json')
    require(lock(data)==read(DIR/'seal.json') and primary['proof']==sha(DIR/'seal.json'),'invalid seal')
    require(primary['skip']==0,'this analysis needs intact IDs')
    cut=read(LAB/'calibration.json')['cut']
    labels={}
    for cam in CNR:
        wanted={r['uid'] for r in data['frames'].values() if r['cam']==cam}
        txt=raw(cam)
        for row in images(txt):
            if row['id'] in wanted:
                labels[row['id']]=dict(cars=[],zone=row['annotationsRectangle'])
        for r in records(txt,wanted):
            labels[r['image_id']]['cars'].append(r['bbox']+[r.get('car_id'),r['area']])
    verify=check_source({str(k):v for k,v in labels.items()},
            dict(test=[p[:2] for p in data['pairs']],frames=data['frames']))
    require(verify==primary['counts'],'projection')
    bycam=defaultdict(list)
    allrows=[]
    for i,(u,v,_) in enumerate(data['pairs']):
        camera=data['frames'][str(u)]['cam']
        study=attribution(labels[u],labels[v],read(packet(i)),cut)
        allrows.append(study)
        bycam[camera].append(study)
    total=combine(allrows)
    cams={k:combine(v) for k,v in bycam.items()}
    for section,scores in [(total,primary['total'])]+[(cams[c],primary['cameras'][c]) for c in CNR]:
        for field in ('gt','pred','hit'):
            require(section['counts'][field]==scores['swap']['X'][field],'X changed')
    out=dict(total=total,cameras=cams,inputs=sha(DIR/'summary.json'),code=code(('failure.py',)))
    save(DIR/'failure.json',out,True)
    print(total,flush=True)


if __name__=='__main__':
    main()
