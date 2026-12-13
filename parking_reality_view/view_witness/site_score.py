"""Count evaluation after proposals are fixed. Site references never enter observation."""
from collections import Counter
from record import PROJECT, LAB, read, write, digest, program
from site_run import STAMP, PART, CODE, SPLIT
from history import source
from points import evaluations, archive, references, assignments
from diagnostics import measures, change_report

VIEWS=('1','2','3')


def compared(first,second,truth):
    summary=Counter()
    for a,b,y in zip(first,second,truth,strict=True):
        if b<a:
            raise ValueError('Primary evidence removed')
        if a==b:continue
        change=abs(b-y)-abs(a-y)
        summary.update(altered=1,added=b-a,improved=int(change<0),worsened=int(change>0),
                       unchanged=int(change==0),delta_abs=change)
    return dict(direct=measures(first,truth),local_extension=measures(second,truth),
                change=dict(summary),base_moves=change_report(first,truth),
                new_moves=change_report(second,truth))


def clock(rows,truth):
    grid=sorted((r['tick'],r) for r in rows if r['tick'] is not None)
    assert [t for t,r in grid]==list(range(0,12301,100))
    out={}
    for name,sel in (('initial',slice(0,30)),('held',slice(30,None)),('all',slice(None))):
        ref=truth[sel]
        frames=[r for _,r in grid[sel]]
        a=[[len(r['main'][c]) for c in VIEWS] for r in frames]
        b=[[x+len(r['local'][c]['more']) for c,x in zip(VIEWS,t,strict=True)]
            for t,r in zip(a,frames,strict=True)]
        out[name]=dict(views=[compared(*[list(t[i] for t in z) for z in (a,b,ref)]) for i in range(3)],
                       sum=compared(*[list(map(sum,z)) for z in (a,b,ref)]),
                       pooled=compared(*[[x for t in z for x in t] for z in (a,b,ref)]),
                       exact_triple=[sum(list(y)==p for y,p in zip(ref,z,strict=True)) for z in (a,b)])
        # Aggregates of the flattened panels have no temporal meaning.
        for field in ('base_moves','new_moves'):del out[name]['pooled'][field]
    return out


def score_positions(data):
    cases={r['frame']:r for r in data['rows'] if r['review_key']}
    tests=list(evaluations(archive()))
    assert {f for _,f,*_ in tests}==set(cases)
    refs=references()
    point_to_view={p:c for c,t in refs.items() for p in t['all']}
    def nearby(b,c):
        return assignments(b,refs[c]['points'],'bottom20')[0]
    positions={c:nearby(data['positions'][c],c) for c in VIEWS}
    out={s:Counter() for s in ('all','initial','held')}
    for p,f,t,legacy,label,_,_ in tests:
        c=point_to_view[p]
        r=cases[f]
        assert round(r['pts'],6)==t
        item='held' if t*10>=SPLIT else 'initial'
        extra=r['local'][c]['more']
        record=Counter(rows=1,positive=int(label=='OCCUPIED'),negative=int(label=='EMPTY'))
        if label=='OCCUPIED':
            orig=r['main'][c]
            new=[r['auxiliary'][c][j] for _,j in extra]
            before=nearby(orig,c)
            after=nearby(orig+new,c)
            base={i for i,j in r['hits'][c]}
            all_loc=base|{i for i,j in extra}
            loc=positions[c].get(p,{}).get('index')
            a,b=p in before,p in after
            x,y=loc in base,loc in all_loc
            record.update(box_a=int(a),box_b=int(b),loc_a=int(x),loc_b=int(y),
                gained_box=int(not a and b),lost_box=int(a and not b),gained_pos=int(not x and y),
                box_replaced=int(a and b and before[p]['index']!=after[p]['index']),
                pos_missing=int(loc is None),pos_without_hit=int(loc is not None and not x),
                missing_both_before=int(not a and not x),missing_both_after=int(not b and not y),
                panels_with_proposal=int(len(extra)>0))
        for k in ('all',item):out[k].update(record)
    assert (out['held']['positive'],out['held']['box_a'],out['held']['loc_a'])==(34,29,29)
    assert out['all']['positive']==45 and not out['all']['negative']
    return out


def run():
    lock=read(STAMP)
    if digest(PART)!=lock['sealed'] or program(*CODE)!=lock['code']:
        raise ValueError('Check field observation and release')
    data=read(PART)
    t,_,_,_=source(PROJECT.parent/'sample_ground_truth.csv',list(range(0,1231,10)))
    grid=clock(data['rows'],t)
    positions=score_positions(data)
    c=Counter()
    for r in data['rows']:
        for v in VIEWS:
            c.update(r['local'][v]['audit'])
    assert sum(c.values())==lock['aux_boxes']
    s=dict(parent=lock['sealed'],code=program('site_score.py'),scopes=grid,positions=positions,
           windows=dict(c),identity=None,site_unique=None,vehicle_precision=None,physical_xy=None)
    write(LAB/'site.json',s)
    print('Held location positives:',positions['held'])
    for row in [*grid['held']['views'],grid['held']['sum']]:
        print('MAE',row['direct']['mae'],row['local_extension']['mae'],row['change'])


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    run()
