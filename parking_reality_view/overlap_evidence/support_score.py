"""Probe targets after sealing image comparisons. Counts here are per suggestion, not cars."""
from collections import Counter,defaultdict
from support import LOCAL,SCOPES
from frozen import read, save, sha, HERE, OUT, OLD, PREV, checked
from decomposition import facts


def ratio(x,y):
    return x/y if y else None


def score(records):
    def report(s):
        a=Counter(z['truth'] for z in s)
        p,n,u=a['occupied'],a['free'],a['unverified']
        assert p+n+u==len(s)
        return dict(proposals=len(s),occupied=p,free=n,unverified=u,
            correct_fraction_of_evaluated=ratio(p,p+n),false_per_occupied=ratio(n,p),
            distinct_evaluated=len({x['id'] for x in s if x['truth']!='unverified'}))
    before=report(records)
    after=report([r for r in records if r['state']=='aligned'])
    details={state:report([r for r in records if r['state']==state]) for state in
             ('insufficient','opposed','tie','aligned')}
    t=ratio(after['occupied'],before['occupied'])
    f=ratio(after['free'],before['free'])
    ok=bool(after['occupied'] and before['occupied']
        and after['free']*before['occupied']<=before['free']*after['occupied'])
    return dict(before=before,after=after,by_evidence=details,
                occupied_kept=t,false_kept=f,ratio_nonincreasing=ok)


def collapsed(items):
    """One vote per target view, photo, and automatic position regardless of the number of peers."""
    target={}
    for row in items:
        previous=target.setdefault(row['id'],row)
        if previous!=row:raise ValueError('Different assessments of the same patch')
    return list(target.values())


def gate(main,daily):
    a,b=main['before'],main['after']
    complete=sum(day['ratio_nonincreasing'] for day in daily)
    keep=bool(a['occupied'] and 2*b['occupied']>=a['occupied'])
    safer=bool(a['free'] and b['occupied'] and 4*b['free']*a['occupied']<=3*a['free']*b['occupied'])
    stable=len(daily)==8 and complete>=6
    return dict(preserve_half=keep,reduce_ratio_quarter=safer,nonworse_days=complete,
                six_of_eight=stable,eligible_for_followup_only=keep and safer and stable)


def run():
    checked()
    z=read(OUT/'support-seal.json')
    if (z['sealed']!=sha(OUT/LOCAL) or z['program']!=sha(HERE/'support.py')
        or z['proposals']!=sha(OLD/'assistance-local.json')):
        raise ValueError('Supplement changed')
    data,labels,mapping=facts()
    table=read(OUT/LOCAL)
    rows=defaultdict(list)
    missing=0
    for item in table:
        keys=[(v,item['day'],m) for v,m in zip(item['views'],item['minutes'],strict=True)]
        if not all(k in labels for k in keys):
            missing+=1
            continue
        key=item['c'],item['day'],item['t']
        assert key in keys
        loc=mapping[item['c']].get(item['i'])
        val=labels[key].get(loc)
        out='unverified' if val is None else 'occupied' if val else 'free'
        result=dict(truth=out,state=item['state'],day=data['test_days'].index(item['day'])+1,
                    id=(key,item['i']))
        for scope in item['allowed']:
            rows[scope].append(result)
    summaries={s:score(rows[s]) for s in SCOPES}
    days=[score([r for r in rows['not_later'] if r['day']==i]) for i in range(1,9)]
    cnt=read(PREV/'assist.json')['scores']['all']['counts']
    assert summaries['any']['before']['occupied']==cnt['extra_occupied']
    assert summaries['any']['before']['free']==cnt['extra_free']
    decision=gate(summaries['not_later'],days)
    unique={s:score(collapsed(rows[s])) for s in SCOPES}
    grouped={k:score(collapsed([r for r in rows['not_later'] if r['day']==k])) for k in range(1,9)}
    omitted={k:score([r for r in rows['not_later'] if r['day']!=k]) for k in range(1,9)}
    outcomes=dict(distinct=unique,distinct_days=grouped,leave_one_day_out=omitted,locked=z['sealed'],program=sha(HERE/'support_score.py'),
           groups=summaries,missing_triple_proposals=missing,days=days,gate=decision)
    save(OUT/'support.json',outcomes)
    for k,r in summaries.items():
        print(k,[(v['occupied'],v['free'],v['unverified']) for v in [r['before'],r['after']]],
                    r['occupied_kept'],r['false_kept'])
    print(decision)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    run()
