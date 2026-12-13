"""After locking the observations, diagnose aggregate changes and spatial repeatability."""
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean
from itertools import product

from frozen import OUT, HERE, MANIFEST, NAMES, checked, read, save, sha
from diagnostics import hist, desc
from history import source


def sign(x):return (x>0)-(x<0)


def phase_record(cases):
    num=Counter()
    for offsets,truth in cases:
        block=set(map(sign,offsets))
        same=all(x==offsets[0] for x in offsets)
        num.update(n=1,same_amount=same,same_sign=len(block)==1,
           nonzero_all=0 not in block,reference_exact_all=all(x==truth for x in offsets),
           reference_exact_some=truth in offsets,reference_sign_all=block=={sign(truth)},
           reference_sign_some=sign(truth) in block,nominal_sign=sign(offsets[0])==sign(truth),
           nominal_amount=offsets[0]==truth,zero_possible=0 in block,both_signs=1 in block and -1 in block,
           nominal_stable_wrong=(len(block)==1 and sign(offsets[0])!=sign(truth)))
    return dict(num)


def by_scene(obj,changes,trim):
    subsets=defaultdict(list)
    for i,(state,u) in enumerate(zip(obj['detail'],changes,strict=True)):
        if trim and not i:continue
        info=state['offsets']
        for typ in ('synchronous','independent'):
            v=info[typ]
            k='unchanged' if not u else 'increase' if u>0 else 'decrease'
            subsets[typ,k].append((v,u))
            subsets[typ,'all'].append((v,u))
            if not u and v[0]:subsets[typ,'nominal_false_change'].append((v,u))
            if u:subsets[typ,'changed'].append((v,u))
    data=defaultdict(dict)
    for (typ,key),pairs in subsets.items():
        data[typ][key]=phase_record(pairs)
    return dict(data)


def frames_by_view(obj):
    result={}
    for i,cam in enumerate(NAMES+('sum',)):
        spans=[]
        for options in obj['frames'][1:]:
            arr=[a[i] if i!=3 else sum(a) for a in options]
            spans.append(max(arr)-min(arr))
        result[cam]=dict(n=len(spans),spread=hist(spans),invariant=spans.count(0))
    return result


def witness_summary(data,margins,changes,hz):
    assigned=defaultdict(Counter)
    events=defaultdict(Counter)
    types=defaultdict(Counter)
    for i,(entry,du) in enumerate(zip(data['detail'],changes,strict=True)):
        if not i:
            assert entry['witness'] is None
            continue
        dp=[y-x for x,y in zip(margins[i],margins[i+1])]
        nominal=entry['offsets']['synchronous'][0]
        scopes=['all','u_changed' if du else 'u_unchanged']
        if not du and nominal:scopes.append('u_unchanged_auto_changed')
        if not du and not any(dp):scopes.append('human_all_stable')
        if not any(dp) and nominal and not du:scopes.append('all_stable_auto_changed')
        if du and nominal:scopes.append('u_changed_auto_changed')
        event=Counter()
        for j,(x,delta) in enumerate(zip(entry['witness'],dp)):
            contexts=scopes+[NAMES[j], 'panel_changed' if delta else 'panel_unchanged']
            m=x['left']+x['right']
            assert x['right']-x['left']==entry['offsets']['by_stream'][j][0]
            for key in contexts:
                assigned[key].update(panel_intervals=1,paired=x['direct'],one_sided=m,
                                     earlier_only=x['left'],later_only=x['right'])
            for idx,(a,b,f,g) in enumerate(zip(x['own'],x['other'],x['repeat_front'],x['repeat_other'],strict=True)):
                new=idx>=x['left']
                excess=nominal!=0 and (new==(nominal>0))
                label='persistent_here_only' if a==hz and b==0 else (
                    'persistent_around_both' if a==b==hz else
                    'only_this_sample' if a==b==0 else 'partial')
                items=dict(observations=1,previous_here=f,previous_missing_side=g,
                           absent_preceding=b==0,present_before_both=(a>0 and b>0),
                           present_all_missing_side=b==hz,present_any_missing_side=b>0,
                           excess_side=excess,excess_repeated=excess and b>0,**{label:1})
                for key in contexts:
                    assigned[key].update(items)
                    types[key][f'{a},{b}']+=1
                event.update(items)
        for key in scopes:
            events[key].update(n=1,nominal_nonzero=nominal!=0,
                any_repeated=event['present_any_missing_side']>0,any_isolated=event['only_this_sample']>0,
                any_persistent_here_only=event['persistent_here_only']>0,
                repeated_on_excess_side=event['excess_repeated']>0,
                repeated_covers_abs_delta=nominal!=0 and event['excess_repeated']>=abs(nominal))
    for x in assigned.values():
        assert x['one_sided']==x['observations']
        assert sum(x[k] for k in ['persistent_here_only','persistent_around_both','partial','only_this_sample'])==x['observations']
    return dict(boxes={k:dict(v) for k,v in assigned.items()},intervals={k:dict(v) for k,v in events.items()},
                repeat_hist={k:dict(v) for k,v in types.items()})


def run():
    inputs=checked()
    proof=read(OUT/'witness-seal.json')
    p=OUT/'witness-private.json'
    assert proof['sealed']==sha(p) and proof['inputs']==read(OUT/MANIFEST)['counts']
    states=read(p)
    m,u,o,_=source(HERE.parents[1]/'sample_ground_truth.csv',inputs['ticks'])
    dy=[b-a for a,b in zip(u,u[1:])]
    result={}
    for hz,obj in states.items():
        measures=dict(all=by_scene(obj,dy,False),after_ten=by_scene(obj,dy,True),
            exposure=frames_by_view(obj),witness=witness_summary(obj,m,dy,int(hz)))
        result[hz]=measures
        print(hz,measures['exposure']['sum'])
        for kind,name in [('synchronous','changed'),('synchronous','nominal_false_change'),('independent','changed'),('independent','nominal_false_change')]:
            part=measures['all'][kind][name]
            print(kind,name,{k:part[k] for k in ['n','same_sign','zero_possible','both_signs','reference_sign_all']})
        for name in ('u_unchanged_auto_changed','u_changed_auto_changed'):
            print(name,measures['witness']['intervals'][name],measures['witness']['boxes'][name])
    save(OUT/'repeatability.json',dict(input_hash=proof['sealed'],cadence=result))


if __name__=='__main__':run()
