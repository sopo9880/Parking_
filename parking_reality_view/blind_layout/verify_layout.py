"""Independent recount and de-duplication of the held-out photographs. No tuning."""
from collections import Counter
from storage import ROOT,read,save,sha,code
from count_trial import MODES,METHODS,source,STUDY
from field_score import match,load
from fit_only import OUTPUT,BLIND,FILES
from make_views import REFERENCE


def components(active, edges):
    """Independent set partition, including singletons. Reject non-cliques."""
    live=set(map(tuple,active))
    assert len(live)==len(active)
    adj={k:set() for k in live}
    for a,b in edges:
        a,b=tuple(a),tuple(b)
        assert a!=b and b not in adj[a]
        adj[a].add(b)
        adj[b].add(a)
    out=[]
    while live:
        todo=[live.pop()]
        group=set(todo)
        while todo:
            v=todo.pop()
            others=adj[v]&live
            todo.extend(others)
            group.update(others)
            live-=others
        assert len(group)==len({c for c,i in group})
        assert all(adj[v]==group-{v} for v in group)
        out.append(group)
    return out


def canonical(edges):
    return {tuple(sorted(map(tuple,e))) for e in edges}


def calculate(components,lookup,truth):
    codes=[{lookup[c][i] for c,i in g if i in lookup[c]} for g in components]
    objects=Counter(code for labels in codes for code in labels)
    missing=len(truth-set(objects))
    extra=len(set(objects)-truth)
    dup=sum(objects.values())-len(objects)
    fused=sum(max(len(u)-1,0) for u in codes)
    unknown=codes.count(set())
    known=len(codes)-unknown
    assert known-len(truth)==dup+extra-missing-fused
    errors=(len(codes)-len(truth),known-len(truth))
    true_set=(not (missing or extra or dup or fused))
    return errors,dict(missed=missing,free=extra,duplicates=dup,
              false_fusions=fused,unpaired=unknown,matched_set=int(true_set),
              exact_and_correct=int(not errors[0] and true_set),
              cancellation=int(not errors[0] and not true_set))


def verify_mode(mode, locked, patches,labels):
    archive=ROOT/(mode+'-private.json')
    meta=read(ROOT/(mode+'-seal.json'))
    assert locked['locked'][mode]==sha(archive)==meta['sealed']
    assert code(*STUDY)==meta['program']
    data=read(archive)
    original=source('ordinary' if mode=='steady' else mode)[0]['table']
    maps={c:match(data['positions'][str(c)],p)[0] for c,p in patches.items()}
    totals={m:Counter() for m in METHODS}
    reductions={m:{} for m in METHODS}
    readings={m:Counter() for m in METHODS}
    reported=locked['scores'][mode]
    daily=Counter()
    matched_rows=Counter()
    for pred,src in zip(data['table'],original,strict=True):
        keys={c:(c,src['day'],t) for c,t in zip(src['cameras'],src['minutes'],strict=True)}
        if any(k not in labels for k in keys.values()):
            continue
        truth={i for k in keys.values() for i,on in labels[k].items() if on}
        daily[src['day']]+=1
        base=canonical(pred['base']['edges'])
        before=None
        for m in METHODS:
            edges=canonical(pred[m]['edges'])
            parts=components(src['active'],edges)
            assert base<=edges and len(parts)==pred[m]['count']
            err,terms=calculate(parts,maps,truth)
            if m=='base':
                before=err
            totals[m].update(terms)
            for i,domain in enumerate(('total','labeled')):
                e=err[i]
                acc=totals[m]
                acc[domain+'_sum']+=abs(e)
                acc[domain+'_sq']+=e*e
                acc[domain+'_hits']+=int(e==0)
                acc[domain+'_improved']+=int(abs(e)<abs(before[i]))
                acc[domain+'_worsened']+=int(abs(e)>abs(before[i]))
            if err!=before:
                matched_rows[m]+=1
            for pair in edges-base:
                # Camera and minute of BOTH pictures. The third picture is deliberately ignored.
                key=tuple((keys[c],i) for c,i in pair)
                ids=[maps[c].get(i) for c,i in pair]
                if None in ids:
                    result='unverified'
                elif ids[0]!=ids[1]:
                    result='different_location'
                else:
                    flags=[labels[keys[c]][ids[0]] for c,i in pair]
                    result=('neither_occupied','inconsistent','both_occupied')[sum(flags)]
                assert reductions[m].setdefault(key,result)==result
                readings[m][result]+=1
    results={}
    for m in METHODS:
        a=reported[m]['all']
        summary=totals[m]
        for dom in ('total','labeled'):
            target=a[dom]
            assert target['n']==sum(daily.values())
            assert (target['absolute_sum'],target['mse_sum'],target['exact'])==tuple(
                summary[dom+'_'+s] for s in ('sum','sq','hits'))
        assert a['changes']['affected']==matched_rows[m]
        assert a['changes']['wrong_at_exact']==summary['cancellation']
        assert sum(readings[m].values())==reported[m]['active_new']['repeated']
        assert a['changes']['exact_locations']==summary['matched_set']
        unique=reductions[m]
        gaps=Counter(abs(k[0][0][2]-k[1][0][2]) for k in unique)
        occupied=Counter(v for k,v in unique.items() if k[0][0][2]==k[1][0][2])
        pairs={tuple(x[0] for x in k) for k in unique}
        day_count=Counter(k[0][0][1] for k in unique)
        results[m]=dict(components=dict(summary),observations=sum(daily.values()),
           active_edges=sum(readings[m].values()),unrepeated_picture_location_pairs=len(unique),
           unrepeated_picture_pairs=len(pairs),days_with_changes=len(day_count),
           day_totals=[day_count[d] for d in sorted(daily)],
           camera_pairs=len({tuple(x[0] for x in k) for k in pairs}),
           unrepeated_support=dict(Counter(unique.values())),same_minute_unrepeated=dict(occupied),
           gap_minutes=[gaps[i] for i in range(6)])
    return results


def run():
    stamp=read(ROOT/'layout-seal.json')
    views=read(ROOT/'views.json')
    assert stamp['code']==code(*FILES)
    assert stamp['outputs']==sha(OUTPUT)
    assert stamp['source']==sha(BLIND)==views['file_sha256']
    assert sha(REFERENCE)==views['evaluation_sha256']
    assert views['catalog_sha256']==sha(ROOT/'source.json')
    locked=read(ROOT/'counts.json')
    assert locked['program']==code('count_score.py')
    patches,labels=load()
    result={}
    for mode in MODES:
        result[mode]=verify_mode(mode,locked,patches,labels)
        print(mode,result[mode]['bottom_plane'],flush=True)
    assert all(all(set(v[k]['components'])==set(v['base']['components']) for k in v) for v in result.values())
    save(ROOT/'verification.json',dict(program=code('verify_layout.py'),compared=sha(ROOT/'counts.json'),
        total_scored=sum(r['observations'] for m in result.values() for r in m.values()),checks=result))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    run()
