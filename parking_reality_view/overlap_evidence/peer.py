"""Account for the difference between active true peers and other-camera suggestions."""
from collections import Counter,defaultdict
import sys

from frozen import checked, read, save, sha, HERE, OLD, PREV, OUT, MANIFEST
sys.path.insert(0,str(HERE.parent/'clock_geometry'))
from decomposition import facts
from assist import LOCATIONS, evidence

STAGES=('no_peer_patch','peers_only_vacant','positive_peer_not_seen','no_target_anchor',
          'no_link_to_positive_peer','linked_peer_not_seen','same_and_positive')


def reason(code,other_reference,other_present,target_anchor,connections):
    shared={c for c,gt in other_reference.items() if code in gt}
    if not shared:return STAGES[0]
    positive={c for c in shared if other_reference[c][code]}
    if not positive:return STAGES[1]
    occupied={c for c in positive if code in other_present[c]}
    if not occupied:return STAGES[2]
    if not target_anchor:return STAGES[3]
    if not positive&connections:return STAGES[4]
    if not occupied&connections:return STAGES[5]
    return STAGES[6]


def run():
    checked()
    sealed=read(OLD/'three-local.json')
    model=sealed['models']
    by_view={(tuple(q['cameras']),q['day'],tuple(q['minutes'])):q['active']
             for q in sealed['table']}
    stamp=read(OLD/'assist-seal.json')
    if sha(OLD/LOCATIONS)!=stamp['output'] or stamp['source']!=read(OUT/MANIFEST)['public']:
        raise ValueError('Remote evidence changed')
    _,labels,mapper=facts()
    lookup={c:{v:i for i,v in pairs.items()} for c,pairs in mapper.items()}
    tally=defaultdict(Counter)
    shots=defaultdict(set)
    for row in read(OLD/LOCATIONS):
        cams=row['cameras']
        group=model['-'.join(map(str,cams))]
        c=row['target']
        at={v:(v,row['day'],m) for v,m in zip(cams,row['minutes'],strict=True)}
        if any(q not in labels for q in at.values()):continue
        keys=['all']
        if len(set(row['minutes']))==1:keys.append('same_minute')
        refs={v:labels[q] for v,q in at.items() if v!=c}
        active=set(row['direct'])
        local={mapper[c][i] for i in active if i in mapper[c]}
        # No official number is visible to the existing transfer code.
        current=by_view[tuple(cams),row['day'],tuple(row['minutes'])]
        assert sorted(i for v,i in current if v==c)==sorted(active)
        assert row['remote']==[[i,[list(t) for t in signals]]
                                for i,signals in evidence(c,current,group['retained'])]
        other={v:{mapper[v][i] for w,i in current if w==v and i in mapper[v]} for v in refs}
        actual=dict(row['remote'])
        connected=defaultdict(set)
        for (v,i),(w,j) in group['retained']:
            if w==c:v,w,i,j=w,v,j,i
            if v==c and i in mapper[c] and mapper[w].get(j)==mapper[c][i]:
                connected[mapper[c][i]].add(w)
        cnt=Counter(targets=1)
        for sid,label in labels[at[c]].items():
            if sid in local:continue
            a=lookup[c].get(sid)
            signals=actual.get(a,[])
            to={mapper[q].get(i) for q,i in signals}
            matching=[q for q,i in signals if mapper[q].get(i)==sid]
            actual_evidence=any(refs[q][sid] for q in matching)
            if label:
                where=reason(sid,refs,other,a is not None,connected[sid])
                assert actual_evidence==(where==STAGES[-1])
                cnt.update({where:1,'lost':1})
            if signals:
                kind='occupied' if label else 'free'
                src=('supported' if actual_evidence else 'same_vacant' if sid in to else
                     'other_slot' if to-{None} else 'unregistered')
                cnt.update({kind+'_extra':1,kind+'_'+src:1})
                shots[kind,src].add((at[c],sid))
        for k in keys:tally[k].update(cnt)
    t=tally['all']
    earlier=read(PREV/'assist.json')['scores']['all']['counts']
    control=read(OUT/'public.json')['scored']['all']['terms']
    assert sum(t[s] for s in STAGES)==t['lost']==control['missed_view_occurrences']
    assert sum(t[s] for s in STAGES[3:])==control['peer_covers_missing_view']
    assert t['occupied_extra']==earlier['extra_occupied'] and t['free_extra']==earlier['extra_free']
    save(OUT/'peer.json',dict(seal=stamp['output'],program=sha(HERE/'peer.py'),
       scopes={k:dict(v) for k,v in tally.items()},
       distinct_per_class_not_additive={a+'_'+b:len(z) for (a,b),z in shots.items()}))
    print(tally)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    run()
