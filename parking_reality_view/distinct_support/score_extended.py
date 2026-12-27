"""Join support and public annotations only after the complete supplement is sealed."""
from collections import Counter, defaultdict
import json
import sys
from time import perf_counter
from extend import FINAL, PATHS, CACHE, lock
from extract import OUT, open_rows, observations, packet, check
from correspond import io,np,g,patches
from verify_dsa import ratio
from rules import separated
from stages import scope,references
from evaluate_pd import export
from field_eval import old


def stream(key):
    with PATHS[key].open(encoding='utf8') as f:
        for line in f:
            yield json.loads(line)


def check_ties(p,d,t,hw,rows):
    tested=[i['i'] for i in rows]
    assert sorted(set(d['idx']['S'])-set(d['idx']['V']))==tested
    if not rows:
        return
    for label in ('direct','separate'):
        ids=[j[label]for j in rows if j[label] is not None]
        assert len(set(ids))==len(ids)
    assert sum(r['direct'] is not None for r in rows)>=sum(r['separate'] is not None for r in rows)
    # Verify assigned pixels through an independently decoded sparse overlap calculation.
    a=patches(p['SN'],hw)
    u=patches(t,hw)
    keep=[a[i]for i in d['idx']['V']]
    selected=[]
    for r in rows:
        assert r['i']>=len(a)
        y=tuple(p['H']['m'][r['i']-len(a)])
        for label in ('direct','separate'):
            j=r[label]
            if j is None:
                continue
            assert ratio(y,tuple(t['m'][j]))>=.50
            if label=='separate':
                # Only the original V membership matters for this independent veto check.
                assert separated(u[j],keep)
                selected.append(u[j])
    for i,v in enumerate(selected):
        for w in selected[:i]:
            assert separated(v,[w])


def update(gp,r,loc=None):
    gp['n']+=1
    d=r['direct'] is not None
    s=r['separate'] is not None
    gp.update(direct=int(d),separate=int(s),unmatched=int(not s),
              direct_only=int(d and not s),separate_only=int(s and not d))
    if loc is not None:
        for k in ('before','after'):
            if k not in loc:
                continue
            gp[k+'_n']+=1
            gp[k+'_H']+=int(loc[k]['self'])
            gp[k+'_H_and_T']+=int(loc[k]['self'] and s)
        gp['same_SE_or_X']+=int(loc['present']['aux'])
        gp['same_SE_or_X_and_T']+=int(s and loc['present']['aux'])


def site(refs,seal,m,extra):
    results=defaultdict(lambda:defaultdict(Counter))
    tests=iter(stream('R'))
    frozen=iter(packet('R'))
    times=[]
    copied=0
    keys=set()
    for (i,hw,obs),candidates in zip(observations(refs),open_rows('R'),strict=True):
        assert i==candidates['i']
        pd=next(frozen) if i%20==0 else None
        for c,(cam,record,(p,d)) in enumerate(zip(io.NAMES,candidates['views'],obs,strict=True)):
            if not record['add']:
                continue
            q=next(tests)
            assert (i,c)==(q['i'],q['c']) and (i,c) not in keys
            keys.add((i,c))
            if pd is None:
                code=f'{i:04}-{c}'
                x=io.read(io.fixed(CACHE/(code+'.json'),q['ref']))
                assert x['plan']==seal['plan'] and x['id']==code
                t=x['T']
                times.append(t['ms'])
            else:
                assert q['ref'] is None and pd['key']==i
                t=pd['views'][c]['T']
                copied+=1
            assert q['ms']==t['ms']
            check_ties(p,d,t,hw,q['test'])
            for r,loc in zip(q['test'],record['add'],strict=True):
                assert r['i']==loc['i']
                if pd is not None:
                    assert r['direct'] is None or loc['independent']['aux']
                flags=loc['flags']
                groups=['all','grid' if pd is not None else 'between']
                groups.extend(k for bit,k in [(1,'small'),(2,'edge'),(4,'neighbor')] if flags&bit)
                for key in groups:
                    update(results[cam][key],r,loc)
    assert next(frozen,None) is None and next(tests,None) is None
    assert seal['summary']['new']==len(times) and copied==seal['summary']['reused']
    for cam in io.NAMES:
        full=m['field']['cases'][cam]['S']
        assert results[cam]['all']['n']==full['n']
        assert results[cam]['small']['n']==full['small']
        results[cam]['grid']['n']+=0
        assert results[cam]['grid']['n']==full.get('independent_n',0)
        assert results[cam]['small']['before_H']==extra[cam]['S_small']['before_self']
    ms=np.asarray(times)
    cost={name:dict(p50_ms=np.median(values),p95_ms=np.percentile(values,95),summed_s=values.sum()/1e3)
          for name,values in (('native',ms[:,0]),('all',ms.sum(axis=1)))}
    return dict(panel=results,measured=cost)


def external(kind,refs,main):
    sys.path.append(str(io.HOME/'ParkingVehicleMasks20261217/deps'))
    from registry import get_refs
    photos=io.public_rows()[:1818] if kind=='public' else io.read(io.FRESH)['images']
    labels=get_refs(photos) if kind=='public' else references(photos)
    stats=defaultdict(Counter)
    for record,(i,key,hw,batch) in zip(stream(kind),io.rows(kind,refs),strict=True):
        assert i==key==record['i']
        (p,d,x,im),=batch
        assert im is None
        cases=record['test']
        check_ties(p,d,x['T'],hw,cases)
        if not cases:
            continue
        b,gt,zone=scope(photos[i],labels,hw,{})
        if gt is None:
            continue
        allowed=g.allowed(np.vstack([old.boxes(p[k]) for k in ('SN','H')]),zone,False)
        bank=patches(p['SN'],hw)+patches(p['H'],hw)
        rows=[j for j in d['idx']['S'] if allowed[j]]
        n=sum(bool(allowed[j])for j in d['idx']['V'])
        mat=g.overlaps([bank[j]for j in rows],gt)
        before=set(g.match(mat[:n],.50).values())
        after=g.match(mat,.50)
        for r in cases:
            if not allowed[r['i']]:
                continue
            ix=rows.index(r['i'])
            assert ix>=n
            if ix not in after:
                groups=['unmatched']
            elif after[ix] in before:
                groups=['reassigned']
            else:
                groups=['fresh']+(['small_truth'] if gt[after[ix]].area<1024 else [])
            for k in ['all']+groups:
                update(stats[k],r)
    for name,summary in main[kind]['observed']['S'].items():
        stats[name]['n']+=0
        assert stats[name]['n']==summary['n']
    return stats


def main():
    t0=perf_counter()
    seal,plan=lock()
    refs=check()
    m=io.read(OUT/'metrics.json')
    extra=io.read(OUT/'checks.json')
    h=io.sha(OUT/'metrics.json')
    assert extra['metrics']==h
    data=dict(metrics=h,seal=io.sha(FINAL),packet=seal,plan=plan,field=site(refs,seal,m,extra['all_unfiltered']),
              site_addition_precision=None,counter_changed=False)
    print('supplementary detections checked',round(perf_counter()-t0,1),flush=True)
    for k in ('public','new'):
        data[k]=external(k,refs,m)
        print(k,round(perf_counter()-t0,1),flush=True)
    export(OUT/'supplement.json',data)
    print('DSA01-S',io.sha(OUT/'supplement.json'))


if __name__=='__main__':
    main()
