"""Public replay: derive every decision and control from integer pair outcomes."""
from collections import Counter
from config_dw import GROUPS, MODES, LAYOUTS, STRESS, SPLIT, need


def scan(doc,layouts=LAYOUTS,exclude=None):
    for sn,runs in doc.items():
        if sn==exclude:
            continue
        for k in layouts:
            for edge,row in runs[str(k)].items():
                yield (GROUPS[0 if int(edge)<2 else 1 if int(edge)==2 else 2],row)


def accepted(method,r):
    return bool(r['fit'] if method=='G' else r['accept'])


def success(method,r):
    lag=r['lag'] if method!='Z' else 0
    return bool(accepted(method,r) and r['geo'] and abs(lag-r['ref'])<=1)


def pooled(items):
    d={}
    for m in MODES:
        c={k:Counter(n=0,approved=0,good=0,bad=0,unconfirmed=0,geometry=0,exact=0,within=0,
                     fit=0,one=0,still=0) for k in GROUPS}
        for group,r in items:
            v=c[group]
            v['n']+=1
            v['fit']+=r['fit']
            approve=accepted(m,r)
            ok=group=='near' and success(m,r)
            v['approved']+=approve
            v['unconfirmed']+=not approve
            v['good']+=ok
            v['bad']+=approve and not ok
            v['one']+=approve and r['links']==1
            v['still']+=r['hits']==0
            if group=='near' and approve:
                v['geometry']+=r['geo']
                lag=0 if m=='Z' else r['lag']
                v['exact']+=lag==r['ref']
                v['within']+=abs(lag-r['ref'])<=1
        d[m]=c
    return d


def rank(items):
    """Upper/lower bounds for all tie resolutions; no label-dependent tie breaking."""
    remaining=sum(r['accept'] for _,r in items)
    result=dict(requested=remaining,low=0,high=0)
    bins={}
    for g,r in items:
        if r['fit']:
            bins.setdefault(r['mass'],[]).append(int(g=='near' and success('G',r)))
    for strength,group in sorted(bins.items(),reverse=True):
        good=sum(group)
        take=min(len(group),remaining)
        result['low']+=max(0,good-len(group)+take)
        result['high']+=min(good,take)
        remaining-=take
    need(remaining==0,'rank')
    return result


def summarize(doc,stage):
    items=list(scan(doc))
    m=pooled(items)
    w,g,z=[m[x]['near'] for x in 'WGZ']
    n=w['n']
    issued=sum(v['approved'] for v in m['W'].values())
    neg=lambda x:sum(m[x][k]['approved'] for k in GROUPS[1:])
    leave={sn:pooled(list(scan(doc,exclude=sn)))['W']['near']['good'] for sn in doc}
    criteria=dict(yield50=2*w['good']>=n,
                  keep70=g['good']>0 and 10*w['good']>=7*g['good'],
                  safe95=issued>0 and 100*w['good']>=95*issued,
                  no_apart=m['W']['apart']['approved']==0,
                  no_replay=m['W']['replay']['approved']==0,
                  reduction90=neg('G')>0 and 10*neg('W')<=neg('G'),
                  clock20=5*(w['good']-z['good'])>=n,
                  leave40=min(leave.values())*5>=2*(n-4))
    if stage=='later':
        criteria=dict(yield40=w['good']*5>=2*n,zero=neg('W')==0,
                      safe90=issued>0 and w['good']*10>=9*issued)
    limiting=Counter(no_basis=0,alignment=0,motion=0,delay=0,usable=0)
    for group,r in items:
        if group=='near':
            cause=('no_basis' if not r['fit'] else 'alignment' if not r['geo'] else
                   'motion' if not r['accept'] else 'delay' if abs(r['lag']-r['ref'])>1 else 'usable')
            limiting[cause]+=1
    need(limiting['usable']==w['good'] and sum(limiting.values())==n,'waterfall')
    return dict(normal=m,narrow=pooled(list(scan(doc,STRESS))),leave=leave,rank=rank(items),
                scenes={sn:pooled(list(scan({sn:doc[sn]}))) for sn in doc},
                gates=criteria,waterfall=limiting)
