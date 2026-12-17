"""Post-seal scoring. Individual records remain on the research PC."""
from collections import Counter,defaultdict
from time import perf_counter
import numpy as np

from common import LAB,read,save,sha,load_split,code,group,require
from associate import overlap,match,rects,area,truth,window
from predict import packet,verify
from inputs import materialize
from measures import LOC,CHANGE,GROUPS,intervals,gates

FAMILIES={'in':CHANGE,'out':CHANGE,'loc':LOC}


def empty():
    return {op:{k:Counter() for k in modes} for op,modes in FAMILIES.items()}|{'counts':Counter()}


def add(group,record):
    group['counts'].update(record['counts'])
    for op,modes in FAMILIES.items():
        for k in modes:
            group[op][k].update(record[op][k])


def base(box,gt):
    matrix=overlap(box,gt)
    pairs=match(matrix,.5)
    hit=np.zeros(len(gt),bool)
    hit[list(pairs.values())]=True
    summary=Counter(gt=len(gt),pred=len(box),hit=len(pairs),tight=len(match(matrix,.75)))
    return summary,hit,pairs,matrix


def subset(cnt,name,hit,mask):
    cnt[name+'_gt']=int(mask.sum())
    cnt[name+'_hit']=int((mask&hit).sum())


def close(a,b,threshold=.5,inside=False):
    return (overlap(a,b,inside)>=threshold).any(1)


def nearby(b):
    x=overlap(b,b,True)
    np.fill_diagonal(x,0.)
    return (x>=.10).any(1)


def changed(arms,now,before,zone):
    result={}
    boxes,ids,_,_=now
    earlier,oldids,_,_=before
    keep=window(boxes,zone)
    old=set(oldids)
    new=np.array([k not in old for k in ids],bool)
    gt=boxes[keep & new]
    stayed=boxes[keep & ~new]
    small=area(gt)<1024
    replaced=close(gt,earlier)
    adjacent=nearby(boxes)[keep & new]
    for k in CHANGE:
        p=rects(arms[k])
        p=p[window(p,zone)]
        c,success,idx,matrix=base(p,gt)
        subset(c,'tiny',success,small)
        subset(c,'replacement',success,replaced)
        subset(c,'open',success,~replaced)
        subset(c,'adjacent',success,adjacent)
        extra=~np.isin(np.arange(len(p)),list(idx))
        persist=close(p,stayed)&extra
        dup=(matrix>=.50).any(1)&extra&~persist
        c['false_persistent']=int(persist.sum())
        c['duplicate']=int(dup.sum())
        c['other']=int(extra.sum()-dup.sum()-persist.sum())
        c['stable_gt']=len(stayed)
        result[k]=c
    return result


def locations(arms,now,before,zone,valid):
    b,ids,_,sizes=now
    past,pids,_,areas=before
    keep=window(b,zone)
    gt=b[keep]
    groups=dict(tiny=area(gt)<1024,adjacent=nearby(b)[keep])
    if valid:
        previous={j:k for k,j in enumerate(pids)}
        present=set(ids)
        edge=nearby(past)
        ix=np.array([previous.get(i,-1) for i in ids],dtype=int)[keep]
        growing=np.zeros(len(b),bool)
        for i,k in enumerate(ids):
            if k in previous:
                j=previous[k]
                growing[i]=bool(edge[j] and sizes[i]>=1.25*areas[j] and sizes[i]-areas[j]>=128)
        groups.update(reveal=growing[keep],fresh=ix<0,fresh_tiny=(ix<0)&groups['tiny'],
                      reveal_tiny=growing[keep]&groups['tiny'])
        lost=past[np.array([a not in present for a in pids],bool)]
    hits={}
    output={}
    for key in LOC:
        p=rects(arms[key])
        p=p[window(p,zone)]
        c,hit,pairs,mat=base(p,gt)
        hits[key]=hit
        for name,mask in groups.items():
            subset(c,name,hit,mask)
        extra=~np.isin(np.arange(len(p)),list(pairs))
        duplicate=extra&(mat>=.5).any(1)
        c['duplicate']=int(duplicate.sum())
        if valid:
            c['departed_overlap']=int((extra&~duplicate&close(p,lost)).sum())
        output[key]=c
    for key in ('A','L'):
        require(output[key]['hit']>=output['I']['hit'],'lost base cardinality')
        output[key]['add']=output[key]['pred']-output['I']['pred']
        output[key]['gain']=output[key]['hit']-output['I']['hit']
        output[key]['newly_matched']=int((hits[key]&~hits['I']).sum())
        output[key]['displaced']=int((hits['I']&~hits[key]).sum())
        output[key]['in_both_blind']=int((hits[key]&~hits['I']&~hits['H']).sum())
        output[key]['released_gain']=int((hits[key]&~hits['I']&groups['reveal']).sum()) if valid else 0
        output[key]['fresh_gain']=int((hits[key]&~hits['I']&groups['fresh']).sum()) if valid else 0
    return output,hits


def stress(record,b,zone):
    l,r=record['band']
    gt=b[window(b,zone)]
    partial=np.maximum(0,np.minimum(r,gt[:,2])-np.maximum(l,gt[:,0]))/(gt[:,2]-gt[:,0])
    groups=dict(hidden=partial>=.95,partial=(partial>=.25)&(partial<.95),
                untouched=partial==0,edge=(partial>0)&(partial<.25))
    result={}
    for k in CHANGE:
        p=rects(record['decisions']['in'][k])
        p=p[window(p,zone)]
        c,hit,_,_=base(p,gt)
        for name,mask in groups.items():
            subset(c,name,hit,mask)
        subset(c,'hidden_tiny',hit,(area(gt)<1024)&groups['hidden'])
        result[k]=c
    return result


def score(item,old,new):
    prev,now=truth(old),truth(new)
    valid=prev[2] and now[2]
    d=item['decisions']
    result=empty()
    result['counts'].update(pairs=1,valid=int(valid),id_skipped=int(not valid))
    result['loc'],hits=locations(d['loc'],now,prev,new['zone'],valid)
    if valid:
        result['in']=changed(d['in'],now,prev,new['zone'])
        result['out']=changed(d['out'],prev,now,old['zone'])
        # How many direct event hits land at positions not already recovered by I or H?
        new_gt=now[0][window(now[0],new['zone'])]
        ids=set(prev[1])
        mask=np.array([j not in ids for j in now[1]],bool)[window(now[0],new['zone'])]
        for k in ('T','R','B','C'):
            evt=rects(d['in'][k])
            evt=evt[window(evt,new['zone'])]
            _,fresh,_,_=base(evt,new_gt[mask])
            result['in'][k]['outside_I']=int((fresh&~hits['I'][mask]).sum())
            result['in'][k]['outside_both']=int((fresh&~hits['I'][mask]&~hits['H'][mask]).sum())
    if 'stress' in item:
        result['stripe']=stress(item['stress'],now[0],new['zone'])
    return result


def compact(record):
    return {op:{arm:[r['hit'],r['gt'],r['pred']] for arm,r in record[op].items()
                   if arm in ('B','C','T')} for op in ('in','out')}


def main():
    start=perf_counter()
    labels=materialize('test')
    data=load_split()
    coverage={g:empty() for g in GROUPS}
    dates=defaultdict(lambda:defaultdict(empty))
    cams=defaultdict(empty)
    stripes=defaultdict(lambda:{m:Counter() for m in CHANGE})
    results=[]
    for i,(u,v) in enumerate(data['test']):
        row=data['frames'][str(v)]
        camera=row['cam']
        name=group(camera)
        item=read(packet('test',i))
        r=score(item,labels[str(u)],labels[str(v)])
        results.append(r)
        add(coverage[name],r)
        add(dates[name][row['day']],r)
        add(cams[camera],r)
        if 'stripe' in r:
            for arm in CHANGE:
                stripes[name][arm].update(r['stripe'][arm])
        if (i+1)%500==0:
            print('score',i+1,round(perf_counter()-start,2),flush=True)
    blocks={g:[compact(dates[g][d]) for d in sorted(dates[g])] for g in GROUPS}
    ci=intervals(blocks)
    verdict=gates(coverage,ci)
    priv=save(LAB/'scores-private.json',results)
    info=dict(gate=verdict,groups=coverage,ci=ci,
              camera={c:v for c,v in cams.items() if group(c)=='cnr'},stress=stripes,day_totals=blocks,
              proof=dict(predictions=sha(LAB/'test-seal.json'),thresholds=sha(LAB/'calibration.json'),
                         labels=sha(LAB/'test-labels-private.json'),rows=priv,
                         code=code(('score.py','measures.py','associate.py','inputs.py'))))
    save(LAB/'metrics.json',info,True)
    print('verdict',verdict,'seconds',round(perf_counter()-start,1),flush=True)


if __name__=='__main__':
    main()
