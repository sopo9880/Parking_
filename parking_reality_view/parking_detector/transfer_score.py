"""Post-lock diagnostics: collisions, site count coverage, and real multi-view position transfer."""
from collections import Counter,defaultdict
from settings_local import BASE,STORE,read,sha,save,hashes,np
from head_control import PANEL as METHODS
from freeze import verify,records,BUNDLE,LOCK,archives,lookup
from scoring import difference,paired
from capture import files
import sys


def triple_score():
    from decomposition import split
    from parking_refs import load,match
    _,prior,loc,_,_,table,_=archives()
    assert prior==read(LOCK)['prior']
    patches,labels=load()
    mapping={v:match(x,patches[v])[0] for v,x in loc.items()}
    grouped=read(BUNDLE)
    rows=[]
    for i,r in enumerate(table):
        keys=lookup(r)
        if set(keys.values())-labels.keys():
            continue
        refs=[labels[k] for k in keys.values()]
        row={'day':r['day'],'combo':tuple(r['cameras']),'lag':max(r['minutes'])-min(r['minutes'])}
        for method in METHODS:
            trial=grouped[method][i]
            row[method]=split(trial,refs,mapping,'graph')
            if method=='A':
                row['old_active_difference']=int(set(map(tuple,r['active']))!=set(map(tuple,trial['active'])))
        old=dict(active=r['active'],graph=r['guarded'],local=len(r['active']))
        row['old']=split(old,refs,mapping,'graph')
        rows.append(row)
    assert len(rows)==4571
    def stats(records):
        base=[r['A']['known_count'] for r in records]
        out={}
        for m in [*METHODS,'old']:
            t=[r[m]['truth'] for r in records]
            actual=[r[m]['total'] for r in records]
            supported=[r[m]['known_count'] for r in records]
            sums=Counter()
            for r in records:
                z=r[m]
                sums.update(z)
                assert z['known_count']-z['truth']==(z['remaining_duplicates']+z['seen_on_free']
                                                     -z['missed_occupied']-z['collapsed_different'])
            out[m]=dict(mapped=difference(supported,t),raw=difference(actual,t),
                        **paired(supported,base,t),account=sums,
                        joint_won=sum(r[m]['exact_locations'] and not r['A']['exact_locations'] for r in records),
                        joint_lost=sum(r['A']['exact_locations'] and not r[m]['exact_locations'] for r in records))
        return out
    all_stats=stats(rows)
    o=all_stats['old']['account']
    assert (o['exact_locations'],o['missed_occupied'],o['remaining_duplicates'])==(730,22225,11080)
    by=defaultdict(list)
    for r in rows:
        by[r['combo']].append(r)
    counts=defaultdict(Counter)
    for group in by.values():
        stats_group=stats(group)
        for k,z in stats_group.items():
            x=stats_group['A']
            gain=x['mapped']['absolute']-z['mapped']['absolute']
            matches=z['account']['exact_locations']-x['account']['exact_locations']
            counts[k].update(better_mae=int(gain>0),worse_mae=int(gain<0),same_mae=int(not gain),
                             better_joint=int(matches>0),worse_joint=int(matches<0),same_joint=int(not matches))
    save(STORE/'transfer-private.json',rows)
    return dict(results=all_stats,combinations=len(by),paired_groups=counts,
                different_base=sum(r['old_active_difference'] for r in rows),
                max_lag_minutes=max(r['lag'] for r in rows),same_minute=sum(not r['lag'] for r in rows))


def transitions(pred,y):
    p=np.diff(np.asarray(pred),axis=0).ravel()
    a=np.diff(np.asarray(y),axis=0).ravel()
    return dict(n=len(a),increase=int((a>0).sum()),decrease=int((a<0).sum()),
                correct_sign=int((p*a>0).sum()),correct_increase=int(((p>0)&(a>0)).sum()),
                correct_decrease=int(((p<0)&(a<0)).sum()),exact_change=int(((p==a)&(a!=0)).sum()),
                unchanged=int((a==0).sum()),spurious=int(((a==0)&(p!=0)).sum()),
                wrong_sign=int((p*a<0).sum()),ignored=int(((p==0)&(a!=0)).sum()))


def site_score():
    sys.path.insert(0,str(BASE/'overlap_evidence'))
    from points import assignments,evaluations,references,archive
    from history import source
    truth,_,_,_=source(BASE.parent/'sample_ground_truth.csv',list(range(0,1231,10)))
    old=read(files('site')[2])
    views=('1','2','3')
    tests=list(evaluations(archive()))
    refs=references()
    lookup_cam={p:c for c,t in refs.items() for p in t['all']}
    boxes=defaultdict(dict)
    all_ticks={}
    control=Counter()
    for m in METHODS:
        for meta,r in records(m,'site'):
            k=meta['key']
            rows=[np.asarray(a,float).reshape(-1,6) for a in r['det']]
            def as_xy(rows):
                return {v:(a[:,:4]/[864,486,864,486]).tolist() for v,a in zip(views,rows,strict=True)}
            boxes[m][k]=as_xy(rows)
            if m=='A':
                boxes['car'][k]=as_xy([a[a[:,5]==2] for a in rows])
                for c in views:
                    x,y=boxes['A'][k][c],old[k][c]
                    control.update(panels=1,same_count=int(len(x)==len(y)),
                                   equal=int(len(x)==len(y) and np.allclose(x,y,atol=1e-6,rtol=0)))
                all_ticks[k]=meta
    assert sorted({int(k) for k,v in all_ticks.items() if v['review_key']})==sorted({f for p,f,*_ in tests})
    boxes['old']=old
    timeline=sorted((v['tick'],k) for k,v in all_ticks.items() if v['tick'] is not None)
    assert [t for t,k in timeline]==list(range(0,12301,100))
    predictions={m:np.array([[len(raw[k][c]) for c in views] for _,k in timeline]) for m,raw in boxes.items()}
    save(STORE/'field-counts-private.json',dict(truth=truth,pred=predictions))
    out={}
    for period,sl in [('all',slice(None)),('held',slice(30,None)),('initial',slice(0,30))]:
        ys=np.asarray(truth)[sl]
        baseline=predictions['A'][sl]
        def metrics(p,b,y):
            return {**difference(p.ravel(),y.ravel()),**paired(p.ravel(),b.ravel(),y.ravel()),
                    'transitions':transitions(p,y)}
        result={}
        for m,all_p in predictions.items():
            p=all_p[sl]
            ok=(p==ys).all(1)
            ok_sum=p.sum(1)==ys.sum(1)
            result[m]=dict(cameras=[metrics(a,b,y) for a,b,y in zip(p.T,baseline.T,ys.T,strict=True)],
                pooled=metrics(p,baseline,ys),panel_sum=metrics(p.sum(1),baseline.sum(1),ys.sum(1)),
                exact_three=int(ok.sum()),sum_masks_errors=int((~ok & ok_sum).sum()))
        out[period]=result
    positions=defaultdict(lambda:defaultdict(Counter))
    for p,f,t,_,label,_,_ in tests:
        key=str(f)
        assert round(all_ticks[key]['pts'],6)==t
        c=lookup_cam[p]
        for m,raw in boxes.items():
            for period in ['all','held' if t>=300 else 'initial']:
                z=positions[period][m]
                z[label]+=1
                if label!='OCCUPIED':
                    continue
                for d in (12,20,30):
                    hits,_=assignments(raw[key][c],refs[c]['points'],'bottom'+str(d))
                    ref,_=assignments(boxes['A'][key][c],refs[c]['points'],'bottom'+str(d))
                    z['near'+str(d)]+=int(p in hits)
                    if d==20:
                        z['sole']+=int(p in hits and hits[p]['sole'])
                        z['new']+=int(p in hits and p not in ref)
                        z['lost']+=int(p not in hits and p in ref)
    assert positions['all']['old']['OCCUPIED']==45 and not positions['all']['old']['EMPTY']
    assert positions['held']['old']['near20']==29 and positions['held']['old']['OCCUPIED']==34
    return dict(counts=out,positions=positions,archive=control,site_unique=None,vehicle_precision=None,
                actual_vehicle_xy=None,independent_site_result=None)


def grade():
    verify()
    triple=triple_score()
    field=site_score()
    out=dict(parent=sha(LOCK),code=hashes('transfer_score.py','scoring.py'),cnr=triple,site=field)
    save(STORE/'transfer-result.json',out,True)
    for m in METHODS:
        v=triple['results'][m]
        s=field['counts']['all'][m]
        pos=field['positions']['all'][m]
        print(m,'CNR',round(v['mapped']['mae'],3),v['account']['exact_locations'],
              'site',round(s['pooled']['mae'],3),s['exact_three'],pos['near20'],flush=True)


if __name__=='__main__':
    grade()
