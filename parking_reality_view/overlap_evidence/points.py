"""Field post-evaluation. Neither manual positions nor human answers enter the detector."""
from collections import Counter, defaultdict
import json
import sys
import cv2 as cv
import numpy as np

from frozen import HERE, OUT, LOCAL, read, sha, save, NAMES, checked
from anchors import base, sealed, SPLIT, inputs
from schedule import D55, D75, OTHERS, eligible, read55, REPLAY, archive
from exact import CACHE, projection
from align import one_to_one
from diagnostics import desc, measures, change_report
from history import source

SCALE=np.array([480,270,480,270])
METHODS=('bottom12','bottom20','bottom30','center12','center20','center30','contains')


def references():
    """Project original scoring points; independently check against the study 83 archive."""
    folder=LOCAL/'ParkingRealityView83'/'evaluation-final'
    layout=read(LOCAL/'ParkingRealityView82'/'legacy-native-final-layout-exact.json')
    mats=projection(read(base.GRID)['monitor_grid']['grid_xy'],1920,1080)
    info={}
    for i,(mat,name) in enumerate(zip(mats,NAMES,strict=True),1):
        roi=layout['rois'][f'cctv{i}']
        w,h=roi['output_size']
        from_local=cv.getPerspectiveTransform(np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]),
                                             np.float32(roi['points']))
        H=np.diag([480/864,270/486,1.])@mat@from_local
        pos={k:q['point'] for k,q in layout['slots'].items() if k.startswith(f'C{i}_')}
        pts=cv.perspectiveTransform(np.float32([list(pos.values())]),H)[0]
        now={key:q for key,q in zip(pos,pts,strict=True) if 0<=q[0]<480 and 0<=q[1]<270}
        prev=read(folder/(name+'-historical.json'))['operator_posthoc']
        old=dict(prev['operator_points_evaluation_only'])
        if set(old)!=set(now) or not all(np.linalg.norm(now[k]-old[k])<.001 for k in old):
            raise ValueError('Historical reference coordinates mismatch')
        info[str(i)]=dict(points=old,all=list(pos),outside=list(set(pos)-set(old)))
    return info


def assignments(boxes,refs,method):
    """Maximize cardinality first, then minimize distance. Uniqueness means degree one at both ends."""
    if method not in METHODS:raise ValueError(method)
    pts=np.asarray(list(refs.values()),float).reshape(-1,2)
    q=np.asarray(boxes,float).reshape(-1,4)*SCALE
    z=(q[:,:2]+q[:,2:])/2
    if method.startswith('bottom'):z[:,1]=q[:,3]
    dist=np.linalg.norm(pts[:,None,:]-z[None,:,:],axis=-1)
    if method=='contains':
        good=((pts[:,None,:]>=q[None,:,:2]) & (pts[:,None,:]<=q[None,:,2:])).all(2)
    else:
        good=dist<=int(method[-2:])
    price=dist/(max(dist.max(initial=0),1)+1)
    i,j=one_to_one(np.where(good,min(dist.shape)+1-price,0))
    by_key={}
    for a,b in zip(i,j,strict=True):
        by_key[list(refs)[a]]=dict(index=int(b),px=float(dist[a,b]),
                    sole=bool(good[a].sum()==1 and good[:,b].sum()==1))
    assert len({r['index'] for r in by_key.values()})==len(by_key)
    return by_key,{k:int(good[i].sum()) for i,k in enumerate(refs)}


def evaluations(stamps):
    schedule=read(OUT/'times-seal.json')
    assert schedule['sources']==[sha(p) for p in [D55,*OTHERS]]
    direct_keys=set()
    wanted=defaultdict(set)
    for f,t,o,typ in eligible():
        local=o['local'] if typ=='direct' else o.get('local_slot_id')
        value=o['human_occupancy'] if typ=='direct' else str(o['value']).strip().upper()
        if local is None or value not in ('OCCUPIED','EMPTY','NOT_VISIBLE','UNKNOWN'):continue
        key=(local,f,t)
        if typ=='direct':direct_keys.add(key)
        wanted[key].add(value)
    again={(o['local'],int(o['frame']),round(float(o['PTS']),6)) for o in read55(D75)}
    if again!=direct_keys or len(direct_keys)!=35:raise ValueError('Repeated sources changed')
    states={}
    with (REPLAY/'inference'/'predictions.jsonl').open(encoding='utf8') as f:
        for line in f:
            r=json.loads(line)
            key=(r['local'],int(r['frame']),round(float(r['pts']),6))
            if key in wanted:
                assert key not in states
                states[key]=(r['supported'],r['state'])
    if set(wanted)!=set(states) or len(wanted)!=47 or any(len(x)!=1 for x in wanted.values()):
        raise ValueError('Archive keys differ from the prior evaluation')
    for key,v in wanted.items():
        local,f,t=key
        assert round(float(stamps[f]),6)==t
        yield local,f,t,key in direct_keys,next(iter(v)),*states[key]


def summarize(rows):
    def group(items):
        pos=[r for r in items if r['value']=='OCCUPIED']
        out=Counter(dict(all_rows=len(items),positions=len({a['local'] for a in items}),
             occupied=len(pos),empty=sum(r['value']=='EMPTY' for r in items),
             not_visible=sum(r['value']=='NOT_VISIBLE' for r in items),
             legacy_supported=sum(r['supported'] for r in pos),
             legacy_positive=sum(r['state']=='OCCUPIED' for r in pos)))
        for r in pos:
            out.update(inside=r['inside'],direct=r['direct'],fixed_site=r['static'],active_site=r['active'],
                sole_direct=r['sole_direct'],sole_site_active=r['sole_active'],
                direct_and_site=r['direct'] and r['active'],
                direct_only=r['direct'] and not r['active'],site_only=r['active'] and not r['direct'],
                neither=not r['direct'] and not r['active'],
                site_unassigned=r['static'] and not r['active'],
                direct_competition=r['eligible']>0 and not r['direct'],
                direct_no_nearby=r['inside'] and r['eligible']==0,
                opportunities=r['static'] and r['direct'])
        return dict(out)
    return {label:group([x for x in rows if cond(x)]) for label,cond in [
              ('all',lambda x:True),('before_300',lambda x:not x['online']),
              ('online',lambda x:x['online']),('common_archive',lambda x:x['supported']),
              ('prior_unserved',lambda x:not x['supported']),
              ('legacy_55',lambda x:x['from55']),('other',lambda x:not x['from55']),
              ('legacy_unknown',lambda x:x['state']=='UNKNOWN')]}


def run():
    cache=checked()
    stored=sealed()
    stamp=read(OUT/'exact-seal.json')
    if (sha(OUT/CACHE)!=stamp['sealed'] or stamp['parent']!=read(OUT/'anchors-seal.json')['sealed']
        or sha(HERE/'exact.py')!=stamp['program']):
        raise ValueError('Exact observations not sealed')
    exact={o['frame']:o for o in read(OUT/CACHE)}
    ref=references()
    points={k:v['points'] for k,v in ref.items()}
    key_to_cam={local:k for k,v in ref.items() for local in v['all']}
    labels=list(evaluations(archive()))
    if {f for _,f,*_ in labels}!=set(exact):raise ValueError('Frame list mismatch')
    rows={}
    totals={}
    evidence={}
    for method in METHODS:
        # Use all locations, even where no historic annotation exists.
        links={}
        dist=[]
        by=[]
        for k,p in points.items():
            r,_=assignments(stored['anchors'][k],p,method)
            links[k]=r
            dist.extend(x['px'] for x in r.values())
            by.append(dict(total=len(ref[k]['all']),in_frame=len(p),anchors=len(stored['anchors'][k]),
                           paired=len(r),sole=sum(v['sole'] for v in r.values())))
        totals[method]=dict(panels=dict(zip(NAMES,by,strict=True)),paired=sum(len(v) for v in links.values()),
               sole=sum(x['sole'] for x in by),distance_px=desc(dist))
        tests=[]
        for local,f,t,direct,value,supported,state in labels:
            k=key_to_cam[local]
            view=exact[f]
            assert round(view['pts'],6)==t
            matched,candidates=assignments(view['boxes'][k],points[k],method)
            present={i for i,_ in view['hits'][k]}
            active=(local in links[k] and links[k][local]['index'] in present)
            tests.append(dict(local=local,frame=f,online=10*t>=SPLIT,value=value,
                 supported=supported,state=state,from55=direct,
                 inside=local in points[k],direct=local in matched,eligible=candidates.get(local,0),
                 sole_direct=local in matched and matched[local]['sole'],static=local in links[k],
                 active=active,sole_active=active and links[k][local]['sole']))
        evidence[method]=tests
        rows[method]=summarize(tests)
    s=rows['bottom20']['all']
    assert (s['occupied'],s['not_visible'],s['legacy_supported'],s['legacy_positive'])==(45,2,12,6)
    save(OUT/'review-private.json',evidence)
    history=source(HERE.parents[1]/'sample_ground_truth.csv',cache['ticks'])
    t,u,o=history[:3]
    sample=[r for r in stored['records'] if r['held'] and not r['t']%100]
    assert len(sample)==94
    reference=[sum(p) for p in t]
    screens={}
    for key,values in [('panel_sum',reference),('unique',u),('occupied',o)]:
        y=values[SPLIT//100:]
        screens[key]={}
        for method,z in [('direct',[sum(r['raw'].values()) for r in sample]),
                         ('active',[sum(map(len,r['hits'].values())) for r in sample])]:
            screens[key][method]=dict(measures=measures(z,y),changes=change_report(z,y))
    meta=dict(program=sha(HERE/'points.py'),input=stamp['sealed'],archived_aligned=True,
       layout_evaluation_only=True,physical_verified=None,owner_precision=None,
       calibrated_empty_rate=None,all_registered=len(key_to_cam),in_image=sum(len(x) for x in points.values()),
       map_only=totals,associations=rows,post_init_definitions_not_equal=screens)
    save(OUT/'points.json',meta)
    print('old occupancy keys',s)
    print('post',rows['bottom20']['online'])
    print('supported',rows['bottom20']['common_archive'])
    for method in METHODS:
        p=rows[method]['all']
        print(method,'map',totals[method]['paired'],totals[method]['sole'],'direct,active on occupied',
            p['direct'],p['active_site'],'exclusive',p['sole_direct'],p['sole_site_active'])


if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    run()
