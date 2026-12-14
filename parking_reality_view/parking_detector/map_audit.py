"""Recalculate the map projections from disjoint sets. No individual camera/frame exports."""
from collections import Counter,defaultdict
from settings_local import STORE,REPORT,read,save,sha,hashes
from scale_freeze import verify,TRIPLE,LOCK
from head_control import PANEL
from adapt_scale import METHODS2

METHODS=(*PANEL,*METHODS2)

def verify_transfers(agg):
    from freeze import BUNDLE
    from parking_refs import load,match
    from decisions import archives,lookup
    _,_,anchors,_,_,table,_=archives()
    patches,labels=load()
    pairing={c:match(loc,patches[c])[0] for c,loc in anchors.items()}
    all_records=read(BUNDLE)
    all_records.update(read(TRIPLE))
    out={}
    for m in METHODS:
        scope=defaultdict(Counter)
        days=defaultdict(Counter)
        for row,r in zip(all_records[m],table,strict=True):
            keys=list(lookup(r).values())
            if any(k not in labels for k in keys):continue
            gt={p for k in keys for p,on in labels[k].items() if on}
            nodes=set(map(tuple,row['active']))
            owner={v:v for v in nodes}
            def root(x):
                while owner[x]!=x:x=owner[x]
                return x
            for p,q in row['graph']['edges']:
                x,y=root(tuple(p)),root(tuple(q))
                if x!=y:owner[x]=y
            parts=defaultdict(set)
            for c,i in nodes:
                part=parts[root((c,i))]
                if i in pairing[c]:part.add(pairing[c][i])
            assert len(parts)==row['graph']['count']
            covered=[s for s in parts.values() if s]
            same=(len(covered)==len(gt) and all(len(x)==1 for x in covered)
                  and set().union(*covered)==gt)
            unknown=len(parts)-len(covered)
            err=len(covered)-len(gt)
            raw=len(parts)-len(gt)
            visible=not unknown
            assert raw==err+unknown
            scores=dict(n=1,occupied_total=len(gt),mapped_absolute=abs(err),raw_absolute=abs(raw),
                        location_joint=int(same),both_raw_and_location=int(same and not raw),
                        count_correct_wrong_location=int(not err and not same),
                        raw_count_wrong_location=int(not raw and not same),unknown=unknown,
                        no_unknown=int(visible),raw_exact=int(not raw),mapped_exact=int(not err),
                        raw_closer=int(abs(raw)<abs(err)),mapped_closer=int(abs(err)<abs(raw)))
            minutes=max(r['minutes'])-min(r['minutes'])
            for key in ('all','same_minute' if minutes==0 else 'different_minute',
                        'occupied' if gt else 'empty',
                        'multi' if len(gt)>1 else 'one_or_fewer'):
                scope[key].update(scores)
            days[r['day']].update(scores)
        total=scope['all']
        old=agg[m]
        assert total['location_joint']==old['account']['exact_locations']
        assert total['raw_count_wrong_location']==old['account']['wrong_at_exact']
        assert total['raw_absolute']==old['raw']['absolute'] and total['mapped_absolute']==old['mapped']['absolute']
        assert total['mapped_exact']==old['mapped']['exact'] and total['raw_exact']==old['raw']['exact']
        assert total['unknown']==old['account']['unknown_only']
        assert total['n']==4571 and scope['same_minute']['n']==26
        for key in ('occupied','empty','multi','one_or_fewer'):scope[key]['n']+=0
        for segment in scope.values():
            if not segment['n']:continue
            segment.update(raw_mae=segment['raw_absolute']/segment['n'],
                           mapped_mae=segment['mapped_absolute']/segment['n'])
        if m=='A':base=days
        by_day={}
        for key in ('mapped_absolute','raw_absolute','location_joint','both_raw_and_location'):
            direction=-1 if key.endswith('absolute') else 1
            changes=[direction*(days[d][key]-base[d][key]) for d in base]
            by_day[key]=dict(n=len(changes),better=sum(d>0 for d in changes),
                             worse=sum(d<0 for d in changes),same=sum(d==0 for d in changes))
        out[m]=dict(scopes=scope,day_contrast=by_day)
    return out


if __name__=='__main__':
    verify()
    result=read(REPORT/'metrics.json')['cnr_three']['results']
    result.update(read(REPORT/'scale.json')['cnr_three'])
    assert next(iter(METHODS))=='A'
    proof=dict(observation_sha=sha(LOCK),code=hashes('map_audit.py'),results=verify_transfers(result))
    print(save(REPORT/'coverage.json',proof,True))
