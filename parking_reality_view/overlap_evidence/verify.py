"""Validation for the local research PC. Fail closed before producing public tables."""
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

from frozen import checked, OUT, HERE, OLD, sha, read, save
from anchors import check_source, inputs, sealed, assignment
from history import source
from sets import enumerate_profiles
from support import LOCAL as PATCHES, scopes
from support_score import gate
from schedule import D55, OTHERS
from points import references

# Independent 0-1 membership definition for the seven nonempty Venn regions.
STRUCTURE=np.array([[1,0,0,1,1,0,1],[0,1,0,1,0,1,1],[0,0,1,0,1,1,1],[1]*7],float)
OBJECTIVES={'ab':[0,0,0,1,0,0,1],'ac':[0,0,0,0,1,0,1],'bc':[0,0,0,0,0,1,1],
            'triple':[0]*6+[1],'distinct_shared':[0,0,0,1,1,1,1]}


def verify_extrema(queries):
    counter=0
    for p,u in set(queries):
        profiles=enumerate_profiles(p,u)
        if not profiles:raise ValueError('No integer explanation')
        target=list(p)+[u]
        for vec in OBJECTIVES.values():
            for sign in (-1,1):
                sol=milp(sign*np.array(vec),integrality=np.ones(7),bounds=Bounds(0,np.inf),
                    constraints=LinearConstraint(STRUCTURE,target,target))
                if not sol.success:raise ValueError('Solver error')
                truth=min(sign*sum(a*b for a,b in zip(v,vec)) for v in profiles)
                if abs(truth-sol.fun)>1.e-7:raise ValueError('Enumeration disagreement')
                counter+=1
    return counter


def verify():
    cache=checked()
    hist=read(OUT/'history.json')
    t,u,_,_=source(HERE.parents[1]/'sample_ground_truth.csv',cache['ticks'])
    if any(not isinstance(v,int) for v in u):raise ValueError('Invalid reference')
    checks=[(m,s) for grp in (t,map(tuple,cache['inputs'])) for m,s in zip(grp,u)]
    n_opt=verify_extrema(checks)
    stamps=check_source()
    rows=inputs()
    online=sealed()
    frames=0
    pos=read(OUT/'anchors-seal.json')
    assert pos['fitter']==sha(HERE.parent/'clock_geometry'/'parking_infer.py')
    for pred,s in zip(online['records'],[v for v in rows if v['t']%5==0],strict=True):
        assert s['t']==pred['t']
        f=pred['frame']
        assert stamps[f] <= s['t']/10+1e-8 < stamps[f+1]
        assert assignment(online['anchors'],s['by_camera_xyxy'])==pred['hits']
        frames+=1
    assert frames==pos['init_n']+pos['online_n']
    views=references()
    proof=read(OUT/'exact-seal.json')
    when=read(OUT/'times-seal.json')
    assert proof['timing']==sha(OUT/'times-private.json')==when['indices']
    assert proof['sealed']==sha(OUT/'exact-private.json')
    assert proof['parent']==when['parent']==pos['sealed']
    assert when['sources']==[sha(p) for p in [D55,*OTHERS]]
    assert read(OUT/'times-private.json')==[q['frame'] for q in read(OUT/'exact-private.json')]
    for item in read(OUT/'exact-private.json'):
        assert item['pts']==stamps[item['frame']]
        assert assignment(online['anchors'],item['boxes'])==item['hits']
    witness=read(OUT/'witness-seal.json')
    assert witness['sealed']==sha(OUT/'witness-private.json')==read(OUT/'repeatability.json')['input_hash']
    assert witness['code']==sha(HERE/'witness.py')
    assert witness['inputs']==hist['sha_counts']==read(OUT/'inputs.json')['counts']
    scores=read(OUT/'points.json')
    assert scores['input']==proof['sealed'] and read(OUT/'stability.json')['evaluation']==sha(OUT/'points.json')
    assert read(OUT/'playback.json')['inputs']==pos['sealed']
    patch=read(OUT/'support-seal.json')
    assert patch['sealed']==sha(OUT/PATCHES)==read(OUT/'support.json')['locked']
    assert patch['proposals']==sha(OLD/'assistance-local.json')==read(OUT/'peer.json')['seal']
    for filename,mod in [('anchors-seal','anchors'),('exact-seal','exact'),('public','public'),
            ('coverage','patch_loss'),('peer','peer'),('points','points'),('stability','stability'),
            ('support-seal','support'),('support','support_score')]:
        assert read(OUT/(filename+'.json'))['program']==sha(HERE/(mod+'.py')),mod
    count=0
    for r in read(OUT/PATCHES):
        assert r['allowed']==scopes(r['gaps']) and min(r['gaps'])>=-5 and max(r['gaps'])<=5
        assert (r['state']=='aligned')==(r['n']>=3 and r['margin']>0)
        count+=1
    assert count==patch['total']
    support=read(OUT/'support.json')
    assert gate(support['groups']['not_later'],support['days'])==support['gate']
    local=dict(optimization_crosschecks=n_opt,feasible_aggregates=len(checks),
         cohort_positions=sum(len(v['points']) for v in views.values()),replayed_frames=frames,
         scheduled_frames=proof['decoded'],replayed_public_suggestions=count,chronology_checked=True,
         real_vehicle_id_truth=None,common_observation_boundary=None)
    save(OUT/'verification.json',local)
    print(local)


if __name__=='__main__':
    if not __debug__:raise ValueError('Enable assertions')
    verify()
