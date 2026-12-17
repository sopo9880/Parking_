"""SR01-X: a second, disjoint window. Never trades a geometric unpaired for a neural guess."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime
from time import perf_counter
import numpy as np

from common import (LAB,META,CNR,load_split,code,sha,read,save,sig,require,chain,image,
                    environment,SEED)
from inputs import images,raw,signatures,info,records
from predict import get_features,SCOPE
from fit import load_head
from network import Extractor,proposals,initialize
from associate import (match,overlap,window,rects,truth,difference,current_only,snap)
from audit import graph,size,convert,check_source
from score import base
from measures import precision,delta,BOOT

DIR=LAB/'exchange'
OPS={'in':('B','C','T','Y','X'),'out':('B','C','T','Y','X'),'swap':('C2','T1','X')}


def plan():
    pool=defaultdict(list)
    for cam in CNR:
        number=int(cam.rsplit('-',1)[-1])
        for p in (META/'CNRPark-EXT'/f'camera{number}').rglob('*.jpg'):
            dt=datetime.strptime(p.stem,'%Y-%m-%d_%H_%M_%S')
            pool[cam,dt.date().isoformat()].append((dt,p))
    dates=sorted({d for _,d in pool})
    require(len(dates)==23,'CNR days')
    group={}
    for cam,day in sorted(pool):
        if day in dates[:2] and cam!=CNR[0]:
            group[cam,day]='first'
        if day in dates[-8:]:
            group[cam,day]='last'
    signatures()
    # Read image inventory fields only. Do not form pairs through missing records.
    past=load_split()['frames']
    load_ids=set(past)
    used=past.values()
    old_raw={r['sha'] for r in used}
    old_pix={r['pixel'] for r in used}
    inventory={r['path']:r for cam in CNR for r in info(cam)}
    frames={}
    manifest=[]
    seen_raw=set()
    seen_pix=set()
    stats=Counter()
    for (cam,day),subset in group.items():
        block=sorted(pool[cam,day])
        for (t,p),(u,q) in zip(block,block[1:]):
            stats['neighbors']+=1
            if not 0<(u-t).total_seconds()<=1860:
                stats['gap']+=1
                continue
            names=[v.relative_to(META).as_posix() for v in (p,q)]
            if any(path not in inventory for path in names):
                stats['no_record']+=1
                continue
            pair=[inventory[path] for path in names]
            if any(r['cam']!=cam or r['day']!=day for r in pair):
                raise ValueError('calendar mismatch')
            if any(str(r['uid']) in load_ids for r in pair):
                stats['overlap']+=1
                continue
            for row in pair:
                uid=str(row['uid'])
                if uid in frames:
                    continue
                b,x=image(row)
                ra,px=sig(b),sig(x)
                require(not (ra in old_raw or ra in seen_raw or px in old_pix or px in seen_pix),'overlapping images')
                seen_raw.add(ra)
                seen_pix.add(px)
                frames[uid]=dict(row,sha=ra,pixel=px)
            manifest.append([*[r['uid'] for r in pair],subset])
            stats[subset]+=1
    return dict(frames=frames,pairs=manifest,counts=dict(stats))


def exact_support(bases,predictions):
    # A snapped result is the original box, not just another object near it.
    chosen={tuple(row) for row in predictions}
    return np.array([tuple(row) in chosen for row in bases],bool)


def decision(before,now,cut):
    a,b=(rects(before['boxes']),rects(now['boxes']))
    e0,e1=(rects(before['events']),rects(now['events']))
    links=match(overlap(b,a),cut['B'])
    after=np.array(list(links),dtype=int)
    prior=np.array(list(links.values()),dtype=int)
    new=np.ones(len(b),bool)
    gone=np.ones(len(a),bool)
    new[after]=False
    gone[prior]=False
    color0=np.asarray(before['color'])>=cut['C']
    color1=np.asarray(now['color'])>=cut['C']
    agrees0=exact_support(a,e0)
    agrees1=exact_support(b,e1)
    both=agrees0[prior]&agrees1[after]
    x_in,x_out=new.copy(),gone.copy()
    x_in[after[both]]=True
    x_out[prior[both]]=True
    def take(x):
        return [list(left)+list(right) for left,right in zip(a[prior[x]],b[after[x]])]
    def one(boxes,unpaired,candidate,events,color,supported):
        return dict(B=boxes[unpaired].tolist(),C=boxes[unpaired|color].tolist(),T=events.tolist(),
                    Y=boxes[unpaired|candidate].tolist(),X=boxes[supported].tolist())
    return {'in':one(b,new,agrees1,e1,color1,x_in),'out':one(a,gone,agrees0,e0,color0,x_out),
            'swap':dict(X=take(both),C2=take(color0[prior]&color1[after]),
                        T1=take(agrees0[prior]|agrees1[after]))}


def camera_pair(head,past,cur,cut):
    def direction(p,q):
        _,c=proposals(head,p[1],q[1],q[0].shape)
        evt=snap(current_only(c,cut['T']),q[2])
        return dict(boxes=q[2].tolist(),events=evt.tolist(),
                    color=difference(p[0],q[0],q[2]).tolist())
    return direction(cur,past),direction(past,cur)


def cfg():
    require(sha(LAB/'calibration.json')==read(LAB/'test-config.json')['cut'],'changed decisions')
    require(sha(LAB/'T-fit.json')==read(LAB/'test-config.json')['head']['T'],'changed T')
    return dict(code=code((*SCOPE,'exchange.py','EXCHANGE_ko.md')),cut=sha(LAB/'calibration.json'),
                head=sha(LAB/'T-fit.json'),env=environment(),primary=sha(LAB/'test-seal.json'))


def packet(i):
    return DIR/'pred'/f'{i:04d}.json'


def lock(source):
    require(cfg()==read(DIR/'config.json'),'exchange code changed')
    hashes=[]
    for i,(u,v,_) in enumerate(source['pairs']):
        p=packet(i)
        r=read(p)
        require(r['order']==i and r['pair']==[source['frames'][str(k)]['pixel'] for k in (u,v)],
                'mismatch')
        hashes.append(sha(p))
    return dict(n=len(hashes),images=len(source['frames']),calendar=source['counts'],
                cfg=sha(DIR/'config.json'),source=sha(DIR/'roster-private.json'),outputs=chain(hashes))


def predict():
    initialize()
    c=cfg()
    save(DIR/'config.json',c,True)
    source=plan()
    save(DIR/'roster-private.json',source)
    cut=read(LAB/'calibration.json')['cut']
    print('disjoint images',len(source['frames']),'pairs',len(source['pairs']),source['counts'],flush=True)
    detector,head=Extractor(),load_head('T')
    before_key=prior=None
    start=perf_counter()
    for i,(u,v,_) in enumerate(source['pairs']):
        if packet(i).exists():
            continue
        a,b=[source['frames'][str(k)] for k in (u,v)]
        x=prior if before_key==u else get_features(detector,image(a)[1])
        y=get_features(detector,image(b)[1])
        before_key,prior=v,y
        original=camera_pair(head,x,y,cut)
        decisions=decision(*original,cut)
        save(packet(i),dict(order=i,pair=[a['pixel'],b['pixel']],inputs=original,choices=decisions))
        if (i+1)%250==0:
            print('X predict',i+1,'sec',round(perf_counter()-start,1),flush=True)
    proof=lock(source)
    save(DIR/'seal.json',proof,True)
    print('sealed',proof,flush=True)


def new_records(d,other):
    old={r[4] for r in other['cars']}
    b,ids,ok,_=truth(d)
    mask=np.array([x not in old for x in ids],bool)
    return b[mask&window(b,d['zone'])],ok


def eval_boxes(boxes,gt,zone):
    all_p=rects(boxes)
    p=all_p[window(all_p,zone)]
    c=base(p,gt)[0]
    # Independent matcher and arithmetic.
    x,y,w,h=zone
    clean=[r for r in boxes if x<=(r[0]+r[2])/2<=x+w and y<=(r[1]+r[3])/2<=y+h]
    ix,un=graph(clean,gt)
    require(c['pred']==len(clean) and c['hit']==size(ix/un>=.5)
            and c['tight']==size(ix/un>=.75),'independent event score')
    return c


def exchange_truth(a,b):
    links=match(overlap(a,b),.5)
    return np.array([list(a[i])+list(b[j]) for i,j in links.items()],float).reshape(-1,8)


def eval_pair(proposals,gt,zone1,zone2):
    a=np.asarray(proposals,float).reshape(-1,8)
    a=a[window(a[:,:4],zone1)&window(a[:,4:],zone2)]
    mat=np.minimum(overlap(a[:,:4],gt[:,:4]),overlap(a[:,4:],gt[:,4:]))
    hit=len(match(mat,.5))
    tight=len(match(mat,.75))
    i0,u0=graph(a[:,:4],gt[:,:4])
    i1,u1=graph(a[:,4:],gt[:,4:])
    require(hit==size((i0/u0>=.5)&(i1/u1>=.5))
            and tight==size((i0/u0>=.75)&(i1/u1>=.75)),'independent exchange score')
    return Counter(gt=len(gt),pred=len(a),hit=hit,tight=tight)


def trial(d,old,now):
    gone,ok0=new_records(old,now)
    new,ok1=new_records(now,old)
    if not (ok0 and ok1):
        return None
    p,a,_=convert(old)
    c,b,_=convert(now)
    require(new.tolist()==[r for k,r in c if k not in a] and
            gone.tolist()==[r for k,r in p if k not in b],'independent IDs')
    gt=exchange_truth(gone,new)
    i,u=graph(gone,new)
    require(size(i/u>=.5)==len(gt),'exchange reference count')
    record={'swap':{k:eval_pair(d['swap'][k],gt,old['zone'],now['zone']) for k in OPS['swap']}}
    for name,gt,zone in [('in',new,now['zone']),('out',gone,old['zone'])]:
        record[name]={k:eval_boxes(d[name][k],gt,zone) for k in OPS[name]}
        require(record[name]['X']['hit']>=record[name]['B']['hit'] and
                record[name]['X']['pred']>=record[name]['B']['pred'],'base not preserved')
    return record


def summarize(rows):
    total={task:{k:Counter(hit=0,tight=0,pred=0,gt=0) for k in arms} for task,arms in OPS.items()}
    for row in rows:
        for op,members in row.items():
            for k,v in members.items():
                total[op][k].update(v)
    return total


def check_ci(days):
    rng=np.random.default_rng(SEED)
    index=rng.integers(0,len(days),(BOOT,len(days)))
    def arm(k):
        a=np.array([[v[k][n] for n in ('gt','pred','hit')] for v in days])
        gt,pred,hit=a[index].sum(1).T
        return np.divide(2*hit,gt+pred,out=np.full(len(hit),np.nan),where=(gt+pred)>0)
    delta=arm('X')-arm('C2')
    valid=np.isfinite(delta)
    lower,upper=np.percentile(delta[valid],(2.5,97.5))
    return dict(lower=float(lower),upper=float(upper),n=int(valid.sum()))


def score():
    initialize()
    start=perf_counter()
    source=read(DIR/'roster-private.json')
    require(lock(source)==read(DIR/'seal.json'),'exchange seal mismatch')
    cut=read(LAB/'calibration.json')['cut']
    labels={}
    for cam in CNR:
        wanted={r['uid'] for r in source['frames'].values() if r['cam']==cam}
        txt=raw(cam)
        for row in images(txt):
            if row['id'] in wanted:
                labels[str(row['id'])]=dict(cars=[],zone=row['annotationsRectangle'])
        for x in records(txt,wanted):
            require(not x['iscrowd'] and x['category_id']==1,'label')
            labels[str(x['image_id'])]['cars'].append(x['bbox']+[x.get('car_id'),x['area']])
    checks=check_source(labels,dict(test=[r[:2] for r in source['pairs']],frames=source['frames']))
    all_rows=[]
    days=defaultdict(list)
    bycam=defaultdict(list)
    byset=defaultdict(list)
    skipped=0
    for i,(u,v,part) in enumerate(source['pairs']):
        row=read(packet(i))
        require(row['choices']==decision(*row['inputs'],cut),'X decision replay')
        item=trial(row['choices'],labels[str(u)],labels[str(v)])
        if item is None:
            skipped+=1
            continue
        b=source['frames'][str(v)]
        days[b['day']].append(item)
        bycam[b['cam']].append(item)
        byset[part].append(item)
        all_rows.append(item)
    total=summarize(all_rows)
    per_cam={c:summarize(r) for c,r in bycam.items()}
    per_set={c:summarize(r) for c,r in byset.items()}
    blocks=[summarize(days[d])['swap'] for d in sorted(days)]
    ci=check_ci(blocks)
    drop={}
    for cam in bycam:
        t=summarize([q for c,s in bycam.items() if c!=cam for q in s])
        drop[cam]=delta(t['in'],'X','B')
    test1=delta(total['swap'],'X','C2')>=.05 and ci['lower']>0 and precision(total['swap']['X'])>=.70
    test2=min(delta(total['in'],'X',k) for k in ('B','C'))>=.01 and min(
          delta(total['out'],'X',k) for k in ('B','C'))>=-.01 and min(drop.values())>0
    result=dict(total=total,days=blocks,cameras=per_cam,subsets=per_set,ci=ci,
                windows=len(all_rows),skip=skipped,counts=checks,
                gate=dict(pair=test1,retention=test2),leave_one_gain=drop,
                verdict_comparisons=len(all_rows)*2*sum(len(k) for k in OPS.values()),
                proof=sha(DIR/'seal.json'),individual=save(DIR/'scored-private.json',all_rows))
    save(DIR/'summary.json',result,True)
    print('exchange',result['gate'],ci,result['windows'],total,round(perf_counter()-start,2),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('step',choices=['predict','score'])
    if cli.parse_args().step=='predict':
        predict()
    else:
        score()
