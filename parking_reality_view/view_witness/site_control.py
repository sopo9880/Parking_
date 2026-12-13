"""Local, post-hoc negative controls; no score or corrected placement is returned to inference."""
from collections import Counter
import numpy as np

from record import LAB, PROJECT, read, digest, write, program
from site_run import STAMP, PART, CODE, SPLIT
from site_score import VIEWS, source, assignments, evaluations, archive, references
from anchors import inputs, assignment
from diagnostics import measures


def rotate(primary, additions, ref):
    """Rotate all columns together, never re-order the primary detector."""
    p,z,y=[np.asarray(t,dtype=int) for t in (primary,additions,ref)]
    if p.shape!=y.shape or z.shape!=y.shape or p.ndim!=2 or len(p)<2 or np.any(z<0):
        raise ValueError('Invalid paired matrix')
    trials=[]
    for offset in range(len(p)):
        e=p+np.roll(z,offset,axis=0)-y
        trials.append([*abs(e).sum(0),abs(e).sum(),abs(e.sum(1)).sum()])
    trials=np.array(trials)
    results={}
    for j,key in enumerate([*['camera_'+str(i+1) for i in range(p.shape[1])],'pooled','sum']):
        n=y.size if key=='pooled' else len(p)
        shifted=trials[1:,j]
        now=int(trials[0,j])
        results[key]=dict(n=n,actual_abs=now,control_count=len(shifted),actual_mae=now/n,
            minimum=shifted.min()/n,median=float(np.median(shifted))/n,maximum=shifted.max()/n,
            lower=int((shifted<now).sum()),equal=int((shifted==now).sum()),higher=int((shifted>now).sum()))
    return results


def compare_neighboring(grid,anchors,samples):
    """Only non-coincident samples of the primary detector. No stock inference."""
    by={}
    for item in samples:
        t=item['t']
        if not SPLIT<=t<=12300 or t%10 not in (2,4,6,8):continue
        if min(t%100,100-t%100)>8:continue
        hits=assignment(anchors,item['by_camera_xyxy'])
        by[t]={c:{i for i,_ in f} for c,f in hits.items()}
    conditions={k:Counter() for k in ('primary','additional','absent')}
    unique={k:Counter() for k in conditions}
    by_cam={c:Counter() for c in VIEWS}
    samples_by_position=Counter()
    for r in grid:
        t=r['tick']
        back=[t-n for n in (2,4,6,8)]
        front=[t+n for n in (2,4,6,8)]
        complete=all(k in by for k in back+front)
        assert complete==(SPLIT<t<12300)
        for c in VIEWS:
            primary={i for i,_ in r['hits'][c]}
            additional={i for i,_ in r['local'][c]['more']}
            for i in range(len(anchors[c])):
                cat='primary' if i in primary else ('additional' if i in additional else 'absent')
                unique[cat][(c,i)] += 1
                tab=conditions[cat]
                tab['all']+=1
                if not complete:
                    tab['incomplete']+=1
                    continue
                pre=sum(i in by[k][c] for k in back)
                post=sum(i in by[k][c] for k in front)
                marks=dict(complete=1,both=int(pre>0 and post>0),prior_only=int(pre>0 and not post),
                    later_only=int(not pre and post>0),neither=int(not pre and not post),
                    eight=int(pre+post==8),prior_samples=pre,later_samples=post)
                tab.update(marks)
                if cat=='additional':
                    by_cam[c].update(marks)
                    samples_by_position[c,i]+=1
    assert sum(t['complete'] for t in conditions.values())==92*sum(map(len,anchors.values()))
    for k,x in conditions.items():
        assert x['complete']==x['both']+x['neither']+x['prior_only']+x['later_only']
        x.update(locations_used=len(unique[k]),largest_position_contribution=max(unique[k].values(),default=0))
    return dict(per_condition=conditions,additional_by_view=by_cam,
        distinct_extra_locations_complete=len(samples_by_position),sample_panels=len(by)*3)


def attribution(held,positions):
    keys=list(evaluations(archive()))
    areas=references()
    mapper={i:c for c,v in areas.items() for i in v['all']}
    fixed={c:assignments(positions[c],areas[c]['points'],'bottom20')[0] for c in VIEWS}
    changes=Counter()
    for r in held.values():
        for c in VIEWS:
            ref=areas[c]['points']
            a=r['main'][c]
            extra=r['local'][c]['more']
            b=[r['auxiliary'][c][j] for _,j in extra]
            before=assignments(a,ref,'bottom20')[0]
            after=assignments(a+b,ref,'bottom20')[0]
            changes.update(reference_points_lost=len(before.keys()-after.keys()),
                reference_points_gained=len(after.keys()-before.keys()),
                reassigned=sum(before[k]['index']!=after[k]['index'] for k in before.keys()&after.keys()))
    for p,f,t,legacy,lab,*_ in keys:
        if f not in held or lab!='OCCUPIED':continue
        r,c=held[f],mapper[p]
        ref=areas[c]['points']
        a=r['main'][c]
        extra=r['local'][c]['more']
        b=[r['auxiliary'][c][j] for _,j in extra]
        before=assignments(a,ref,'bottom20')[0]
        after=assignments(a+b,ref,'bottom20')[0]
        if p in before or p not in after:continue
        i=after[p]['index']-len(a)
        changes.update(gain=1,actual_auxiliary=int(i>=0),
            same_automatic_position=int(i>=0 and fixed[c].get(p,{}).get('index')==extra[i][0]))
    return changes


def run():
    stamp=read(STAMP)
    assert digest(PART)==stamp['sealed'] and program(*CODE)==stamp['code']
    raw=read(PART)
    prev=read(LAB/'site.json')
    assert prev['parent']==stamp['sealed']
    grid=sorted([r for r in raw['rows'] if r['tick'] is not None and r['tick']>=SPLIT],
                key=lambda r:r['tick'])
    panels,_,_,_=source(PROJECT.parent/'sample_ground_truth.csv',list(range(0,1231,10)))
    truth=np.asarray(panels[30:],int)
    direct=[[len(r['main'][c]) for c in VIEWS] for r in grid]
    aux=np.array([[len(r['auxiliary'][c]) for c in VIEWS] for r in grid],int)
    ext=[[len(r['local'][c]['more']) for c in VIEWS] for r in grid]
    timing=rotate(direct,ext,truth)
    for name in ('sum','pooled'):
        assert timing[name]['actual_mae']==prev['scopes']['held'][name]['local_extension']['mae']
    methods=dict(views=[measures(x.tolist(),y.tolist()) for x,y in zip(aux.T,truth.T,strict=True)],
        sum=measures(aux.sum(1).tolist(),truth.sum(1).tolist()),
        pooled=measures(aux.flatten().tolist(),truth.flatten().tolist()),
        exact_triple=int((aux==truth).all(1).sum()))
    neighborhood=compare_neighboring(grid,raw['positions'],inputs())
    check={r['frame']:r for r in raw['rows'] if r['review_key'] and r['pts']*10>=SPLIT}
    detail=attribution(check,raw['positions'])
    assert detail['gain']==prev['positions']['held']['gained_box']
    out=dict(parent=stamp['sealed'],code=program('CONTROL_ko.md','site_control.py'),
        rotation=timing,auxiliary_only=methods,neighboring=neighborhood,attribution=detail)
    print('Timing:',timing['sum'],timing['pooled'])
    print('Other samples:',neighborhood['per_condition']['additional'])
    print('Secondary only:',methods['sum']['mae'],methods['pooled']['mae'],'point check',detail)
    write(LAB/'site-check.json',out)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    run()
