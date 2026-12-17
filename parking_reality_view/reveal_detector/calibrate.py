"""Choose thresholds only from the development fold. Use the identical gates on every test camera."""
from collections import Counter,defaultdict
import numpy as np

from common import LAB,read,load_split,require,save,sha
from associate import (match,overlap,rects,truth,window,unmatched,current_only,snap,augment)
from predict import verify,packet

EVENT_GRID=tuple(i/20 for i in range(1,19))


def counts(scores,n,m):
    return dict(hits=len(match(scores,.50)),gt=n,pred=m)


def choose(counters):
    scoreboard=[]
    for cut,bucket in sorted(counters.items()):
        require(set(bucket)=={'pucpr','ufpr04'},'two development groups')
        f=np.mean([2*s['hits']/(s['pred']+s['gt']) for s in bucket.values()])
        scoreboard.append(dict(cut=cut,mean_f1=float(f),dev={k:dict(v) for k,v in bucket.items()}))
    return max(scoreboard,key=lambda x:(x['mean_f1'],x['cut'])),scoreboard


def collect(examples,arm,best_b=None):
    stats=defaultdict(lambda:defaultdict(Counter))
    is_position=arm.startswith('all')
    for source,raw,before,car,new,full,zone,valid in examples:
        if not valid and not is_position:
            continue
        expected=full if is_position else new
        def add(cut,p):
            chosen=p[window(p,zone)]
            stats[cut][source].update(counts(overlap(chosen,expected),len(expected),len(chosen)))
        if arm=='B':
            for i in range(1,9):
                add(i/10, car[unmatched(car,before,i/10)])
        elif arm=='C':
            lack=unmatched(car,before,best_b)
            d=np.asarray(raw['inD'])
            for cut in (*(i/20 for i in range(1,11)),1.):
                add(cut,car[lack|(d>=cut)])
        else:
            proposals=raw[arm if is_position else 'in'+arm]
            for cut in EVENT_GRID:
                candidates=current_only(proposals,cut)
                add(cut,augment(car,candidates) if is_position else snap(candidates,car))
    return choose(stats)


def select():
    verify('dev')
    data=load_split()
    labels=read(LAB/'dev-labels-private.json')
    require(set(labels)=={str(k) for pair in data['dev'] for k in pair},'unexpected calibration source')
    examples=[]
    for i,(u,v) in enumerate(data['dev']):
        raw=read(packet('dev',i))['raw']
        old,cur=labels[str(u)],labels[str(v)]
        _,previous,pok,_=truth(old)
        b,ids,nok,_=truth(cur)
        keep=window(b,cur['zone'])
        first=np.array([j not in set(previous) for j in ids],dtype=bool)
        examples.append((data['frames'][str(v)]['cam'],raw,rects(raw['I0']),rects(raw['I']),
                         b[first&keep],b[keep],cur['zone'],pok and nok))
    cuts={}
    trace={}
    for mode in ('B','C','T','S','allT','allS'):
        win,trace[mode]=collect(examples,mode,cuts.get('B'))
        cuts[mode]=win['cut']
        print(mode,win,flush=True)
    save(LAB/'calibration.json',dict(grid=trace,cut=cuts,valid=sum(x[-1] for x in examples),
         n=len(examples),labels=sha(LAB/'dev-labels-private.json'),dev=sha(LAB/'dev-seal.json')),True)


def locked_cut():
    verify('dev')
    record=read(LAB/'calibration.json')
    require(record['labels']==sha(LAB/'dev-labels-private.json') and record['dev']==sha(LAB/'dev-seal.json'),
            'dev seal')
    for k,rows in record['grid'].items():
        for s in rows:
            f=np.mean([2*d['hits']/(d['pred']+d['gt']) for d in s['dev'].values()])
            require(f==s['mean_f1'],'score trace')
        require(max(rows,key=lambda row:(row['mean_f1'],row['cut']))['cut']==record['cut'][k],
                'threshold altered')
    return record['cut']


if __name__=='__main__':
    select()
    print('frozen',locked_cut(),sha(LAB/'calibration.json'))
