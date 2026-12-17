"""Integer ledgers only. The four methods share a geometry, not all of the proposed lags."""
from config_tr import MODES, GROUPS, KIND, need, prior


def each(doc):
    for sn,layouts in doc.items():
        for k,run in layouts.items():
            for n,r in run.items():
                yield int(sn),int(k),int(n),KIND[int(n)],r


def lag(m,r):
    return r['pool'][0] if m=='P' else r['first'][0]


def success(m,group,r):
    return int(group=='near' and r['geo'] and abs(lag(m,r)-r['ref'])<=1 and r['take'][MODES.index(m)])


def count(lines):
    out={}
    for idx,m in enumerate(MODES):
        out[m]={}
        for g in GROUPS:
            rows=[r for _,_,_,kind,r in lines if g==kind]
            approved=sum(r['take'][idx] for r in rows)
            good=sum(success(m,g,r) for r in rows)
            out[m][g]=dict(n=len(rows),approved=approved,good=good,bad=approved-good,held=len(rows)-approved)
    return out


def problem(r):
    if not r['geo']:
        return 'geometry'
    if not r['first'][-1]:
        return 'first'
    p,n,s,w,rival,far,ok=r['confirm']
    if n<8 or s<10 or w<4000:
        return 'sparse'
    if w<=rival:
        return 'alternative'
    if far>7:
        return 'remote'
    need(ok and r['take'][3],'certificate')
    return 'imprecise' if abs(r['first'][0]-r['ref'])>1 else 'usable'


def effect(lines):
    # First applicable reason for rejection of a positive pair.
    counts={k:0 for k in ('geometry','first','sparse','alternative','remote','imprecise','usable')}
    pairs={g:dict(both=0,neither=0,H_only=0,R_only=0) for g in GROUPS}
    veto={g:dict(sparse=0,alternative=0,remote=0,approved=0,not_proposed=0) for g in GROUPS}
    for _,_,_,g,r in lines:
        if g=='near':
            counts[problem(r)]+=1
        w,_,h,z=r['take']
        pairs[g]['both' if h and z else 'H_only' if h else 'R_only' if z else 'neither']+=1
        _,n,s,v,top,rem,_=r['confirm']
        why=('not_proposed' if not w else 'sparse' if n<8 or s<10 or v<4000 else
             'alternative' if v<=top else 'remote' if rem>7 else 'approved')
        veto[g][why]+=1
    return dict(positive=counts,comparison=pairs,filtering=veto)


def check_first(stage,doc):
    if stage=='test':
        return 0
    original=prior(('dev' if stage=='dev' else 'test')+'-counts')
    checked=0
    for sn,k,n,g,r in each(doc):
        if n<5:
            old=original[str(sn)][str(k)][str(n)]
            need(r['first']==[old[key] for key in ('lag','hits','span','peak','other','links','accept')],'W replay')
            need(all(r[a]==old[a] for a in ('mm','geo','ref')),'prior pose')
            checked+=1
    return checked


def summary(stage,doc):
    lines=list(each(doc))
    table=count(lines)
    extra=effect(lines)
    by_scene={sn:count(list(each({sn:rows}))) for sn,rows in doc.items()}
    near=table['R']['near']
    good=near['good']
    need(good==extra['positive']['usable'],'coverage')
    result=dict(method=table,per_scene=by_scene,replicated=check_first(stage,doc),**extra)
    if stage=='june':
        keys=[(s,k,n) for s,k,n,g,r in lines if g=='swap' and r['take'][0]]
        need(sorted(keys)==[(3,0,4),(9,0,3)],'known mistakes')
        result['regression']=dict(blocked=sum(not r['take'][3] for _,_,_,g,r in lines
                                             if g=='swap' and r['take'][0]),known=len(keys))
    if stage=='test':
        result['blocks']={k:count([z for z in lines if (z[0]<21)==am]) for k,am in [('AM',True),('PM',False)]}
        result['leave']={sn:good-by_scene[sn]['R']['near']['good'] for sn in doc}
        control=table['W']['near']['good']
        approved=sum(table['R'][k]['approved'] for k in GROUPS[:-1])
        err=lambda m:sum(table[m][k]['bad'] for k in GROUPS[1:-1])
        result['gates']=dict(coverage=2*good>=near['n'],keep=control>0 and 10*good>=7*control,
                           precision=approved>0 and 100*good>=95*approved,
                           apart=not table['R']['apart']['bad'],swap=not table['R']['swap']['bad'],
                           jump=not table['R']['jump']['bad'],reduction=err('P')>0 and 5*err('R')<=err('P'),
                           leave=5*min(result['leave'].values())>=2*(near['n']-4))
    return result


def outcome(june,test):
    return {**test['gates'],'regression':june['regression']['blocked']==june['regression']['known']==2}
