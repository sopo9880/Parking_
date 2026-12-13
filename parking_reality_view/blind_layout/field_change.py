"""Late-window transition diagnostic. No vehicle identities, annotations or facility totals."""
from collections import defaultdict
from itertools import combinations
import sys
from time import perf_counter
import psutil
import numpy as np
from storage import ROOT,save,code,SRC,private_dir
from field_fit import checked
sys.path.append(str(SRC.parent/'clock_geometry'))
from parking_infer import observe,box_iou

VIEWS=('1','2','3')
PAIRS=tuple(combinations(VIEWS,2))
GRIDS={'two':(0,5),'five':(0,2,4,6,8),'exclusive':(2,4,6,8)}
HALVES=((0,450),(480,930))


def transitions(x):
    if len(x)<20:
        raise ValueError('Need two complete ten-second intervals')
    s=np.vstack([np.zeros((1,x.shape[1]),dtype=float),np.cumsum(x,0)])
    a=s[10:]-s[:-10]
    return (a[10:]-a[:-10])/10.


def norm(z):
    size=np.linalg.norm(z,axis=0)
    return z/np.where(size>0,size,1.)


def unique(x):
    return (x>=x.max(1,keepdims=True)-1.e-12)&(x>1.e-12)


def compare(a,b):
    """Simultaneous evidence only. Shift the whole camera, preserving its spatial dependence."""
    l,r=norm(a),norm(b)
    assert len(l)==len(r)
    score=l.T@r
    left,right=unique(score),unique(score.T).T
    mutual=left&right&(left.sum(1,keepdims=True)==1)&(right.sum(0,keepdims=True)==1)
    best=np.array([(l.T@np.roll(r,s,axis=0)).max() for s in range(len(l))])
    pre=[]
    for i,j in np.argwhere(mutual):
        p=min(1.,len(PAIRS)*np.count_nonzero(best>=score[i,j]-1.e-12)/len(best))
        pre.append((int(i),int(j),float(score[i,j]),float(p)))
    return pre


def stats(x):
    plus=x>=1-1.e-10
    minus=x<=-1+1.e-10
    hit=(plus|minus).any(0)
    return dict(anchors=x.shape[1],nonzero=int((np.abs(x)>1e-10).any(0).sum()),
            any_complete=int(hit.sum()),both_directions=int((plus.any(0)&minus.any(0)).sum()),
            full_rises=int(plus.sum()),full_falls=int(minus.sum()))


def neighbors(x,boxes):
    positive=x>=1-1.e-10
    negative=x<=-1+1.e-10
    overlap=box_iou(boxes[:,None,:],boxes[None,:,:])>0
    n=negative.astype(int)@overlap.astype(int)
    return dict(up=int(positive.sum()),with_opposite_neighbor=int((positive&(n>0)).sum()),
              intervals_with_opposite_neighbor=int((positive&(n>0)).any(1).sum()))


def history():
    stream,h1=checked('first')
    baseline,h2=checked('repeat')
    anchors={c:np.asarray(baseline['anchors'][c],float) for c in VIEWS}
    index={r['t']:r['hits'] for r in baseline['records']}
    states={c:np.zeros((9300,len(a)),np.uint8) for c,a in anchors.items()}
    ticks=[]
    for rec in stream['samples']:
        t=rec['t']
        if not 3000<=t<12300:
            continue
        ticks.append(t)
        for c in VIEWS:
            links=observe(rec['by_camera_xyxy'][c],anchors[c])
            if t%5==0:
                assert links==index[t][c]
            for i,j in links:
                states[c][t-3000,i]=1
    assert ticks==sorted({k for k in range(3000,12300) if k%2==0 or k%5==0})
    return anchors,states,dict(positions=h2,observations=h1,replayed_2hz=sum(t%5==0 for t in ticks),
                              unique_timestamps=len(ticks))


def dual_sign(x,y):
    up=(x>=1-1.e-10)&(y>=1-1.e-10)
    down=(x<=-1+1.e-10)&(y<=-1+1.e-10)
    return set([1]*int(up.any())+[-1]*int(down.any()))


def score_grid(anchors,states,offsets):
    seconds={c:raw.reshape(930,10,-1)[:,list(offsets),:].mean(1) for c,raw in states.items()}
    halves=[{c:transitions(seq[a:b]) for c,seq in seconds.items()} for a,b in HALVES]
    full={c:transitions(seq) for c,seq in seconds.items()}
    result={}
    for c in VIEWS:
        first,second=(np.abs(seq[c])>=1-1.e-10 for seq in halves)
        result[c]=dict(entire=stats(full[c]),adjoining=neighbors(full[c],anchors[c]),
           halves=[stats(seq[c]) for seq in halves],
           complete_in_both=int((first.any(0)&second.any(0)).sum()))
    pairs={}
    kept=set()
    corroborated=set()
    potential=set()
    scores=[]
    for a,b in PAIRS:
        halves_data=[]
        passing=[]
        sign_sets=[]
        for h,seq in enumerate(halves):
            x,y=seq[a],seq[b]
            assert len(x)==len(y)==431
            proposals=compare(x,y)
            accepted={(i,j) for i,j,score,p in proposals if p<=.05}
            signs={(i,j):dual_sign(x[:,i],y[:,j]) for i in range(x.shape[1]) for j in range(y.shape[1])}
            sign_sets.append(signs)
            halves_data.append(dict(mutual=len(proposals),passed=len(accepted),
                     min_adjusted_p=min((p for i,j,s,p in proposals),default=None),
                     max_score=max((s for i,j,s,p in proposals),default=None),
                     complete_pairs=sum(bool(v) for v in signs.values())))
            passing.append(accepted)
            scores.append([a,b,h,proposals])
        repeated=passing[0]&passing[1]
        complete={(i,j) for (i,j),v in sign_sets[0].items() if v and sign_sets[1][i,j]
                       and len(v|sign_sets[1][i,j])==2}
        kept.update((a,b,i,j) for i,j in repeated)
        potential.update((a,b,i,j) for i,j in complete)
        corroborated.update((a,b,i,j) for i,j in repeated&complete)
        pairs[a+'-'+b]=dict(comparisons=len(anchors[a])*len(anchors[b]),
            halves=halves_data,repeated=len(repeated),complete_reversal=len(complete),
            repeat_with_reversal=len(repeated&complete))
    totals=dict(screened=sum(t['comparisons'] for t in pairs.values()),
       kept_both=len(kept),complete_reversal=len(potential),corroborated=len(corroborated))
    return dict(views=result,pairs=pairs,summary=totals),[kept,potential,corroborated],scores


def run():
    private_dir()
    start=perf_counter()
    anchors,states,inputs=history()
    extract=perf_counter()
    controls={}
    logs={}
    tests=[]
    for key,offsets in GRIDS.items():
        record,values,logs[key]=score_grid(anchors,states,offsets)
        tests.append(values)
        controls[key]=record
    agree=[len(set.intersection(*cases)) for cases in zip(*tests,strict=True)]
    lock=save(ROOT/'changes-private.json',logs)
    report=dict(controls=controls,shared=dict(across_grids=agree[0],common_reversals=agree[1],
           all_checks=agree[2]),sealed=lock,input=inputs,
           program=code('field_change.py','field_fit.py','storage.py'),
           hours_replaced_by_blocks=False,identity_verified=None,site_total=None,
           assignment_seconds=extract-start,elapsed_seconds=perf_counter()-start,
           ram_mib=psutil.Process().memory_info().peak_wset/2**20)
    save(ROOT/'field-change.json',report)
    for k,v in controls.items():
        print(k,v['summary'])
        print([(c,r['entire'],r['complete_in_both'],r['adjoining']) for c,r in v['views'].items()])
        print([[t['passed'] for t in x['halves']] for x in v['pairs'].values()])
    print(report['shared'])


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    run()
