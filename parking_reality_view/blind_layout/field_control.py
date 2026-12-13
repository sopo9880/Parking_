"""Post-hoc self-control, disjoint in sampling instants only."""
from collections import Counter
from time import perf_counter
import numpy as np
from storage import ROOT,save,read,sha,code
from field_change import GRIDS,VIEWS,HALVES,PAIRS,transitions,history,compare,norm,unique

SEED=527019


def magnitude(x,y):
    """Maximum synchronized increase and decrease for every pair. Never select a lag."""
    def strength(a,b):
        return np.maximum(np.minimum(a[:,:,None],b[:,None,:]).max(axis=0),0)
    return strength(x,y),strength(-x,-y)


def reversal(a,b):
    return np.maximum(np.minimum(a[0],b[1]),np.minimum(a[1],b[0]))


def dist(z):
    return dict(n=int(z.size),p50=float(np.median(z)),p95=float(np.percentile(z,95)),
             maximum=float(np.max(z)))


def control(a,b,order):
    """Blind to the spatial index until after matching."""
    y=b[:,order]
    x=a
    candidates=compare(x,y)
    scores=norm(x).T@norm(y)
    top=unique(scores)
    links={(i,j) for i,j,s,p in candidates if p<=.05}
    unambiguous=np.where(top.sum(1)==1,top.argmax(1),-1)
    # Restore evaluation labels only after all scores and filters.
    pairs={(i,int(order[j])) for i,j in links}
    true={i for i,j in pairs if i==j}
    best=sum(v>=0 and int(order[v])==i for i,v in enumerate(unambiguous))
    signal_a=np.linalg.norm(a,axis=0)>0
    signal_b=np.linalg.norm(b,axis=0)>0
    result=dict(total=len(order),both=int((signal_a&signal_b).sum()),one=int((signal_a^signal_b).sum()),
         neither=int((~signal_a&~signal_b).sum()),ties=int((top.sum(1)>1).sum()),found_at_one=int(best),
         supported=len(pairs),correct_supported=len(true),other_supported=len(pairs)-len(true))
    return pairs,result


def control_mapping(grids):
    rng=np.random.default_rng(SEED)
    total=Counter()
    by_camera={}
    for c in VIEWS:
        values=[]
        details=[]
        n=grids['two'][c].shape[1]
        for t0,t1 in HALVES:
            first,second=[transitions(grids[m][c][t0:t1]) for m in ['two','exclusive']]
            order=rng.permutation(n)
            kept,z=control(first,second,order)
            values.append(kept)
            details.append(z)
        same=values[0]&values[1]
        z=dict(sites=n,correct_both=sum(i==j for i,j in same),wrong_both=sum(i!=j for i,j in same))
        total.update(z)
        by_camera[c]=dict(halves=details,**z)
    pooled=[]
    for n in (0,1):
        accum=Counter()
        for row in by_camera.values():
            accum.update(row['halves'][n])
        assert accum['both']+accum['one']+accum['neither']==accum['total']
        pooled.append(dict(accum))
    return dict(camera=by_camera,pooled=dict(halves=pooled,**total))


def paired_strength(secs,log):
    stats={}
    all_values=[]
    flags=[set(),set()]
    for i,j in PAIRS:
        pair=tuple((transitions(secs[i][t0:t1]),transitions(secs[j][t0:t1])) for t0,t1 in HALVES)
        strength=reversal(*(magnitude(x,y) for x,y in pair))
        logs=[next(z[3] for z in log if (i,j,n)==tuple(z[:3])) for n in range(2)]
        passed=[]
        for t,((x,y),row) in enumerate(zip(pair,logs,strict=True)):
            assert np.allclose(np.array(compare(x,y)),np.array(row))
            accepted={(a,b) for a,b,s,p in row if p<=.05}
            flags[t].update((i,j,a,b) for a,b in accepted)
            passed.append(accepted)
        x,y=pair[1]
        top=unique(norm(x).T@norm(y))
        rank=sum(bool(top[a,b] and top[a].sum()==1) for a,b in passed[0])
        mutual=sum((a,b) in passed[0] for a,b,s,p in logs[1])
        stats[i+'-'+j]=dict(scores=dist(strength),first_pass=len(passed[0]),
            top1_second=rank,mutual_second=mutual,passing_second=len(passed[0]&passed[1]))
        all_values.extend(strength.ravel())
    return dict(pairs=stats,pooled=dist(np.array(all_values))),flags


def contamination(states):
    out=[]
    for c,x in states.items():
        frames=x.reshape(930,10,-1)
        two=frames[:,GRIDS['two']].mean(1)
        delta=transitions(two)
        for k,i in zip(*np.where(np.abs(delta)>1-1e-10)):
            all_five=frames[k:k+20,GRIDS['five'],i]
            extra=frames[k:k+20,GRIDS['exclusive'],i]
            expected=np.repeat([0,1] if delta[k,i]>0 else [1,0],10)
            y=np.count_nonzero(all_five!=expected[:,None])
            u=np.count_nonzero(extra!=expected[:,None])
            assert y==u
            out.append(dict(rise=bool(delta[k,i]>0),mismatch_in_100=int(y),
                 mismatch_before=int(np.count_nonzero(extra[:10]!=expected[:10,None])),
                 mismatch_after=int(np.count_nonzero(extra[10:]!=expected[10:,None]))))
    return sorted(out,key=lambda z:z['mismatch_in_100'])


def run():
    start=perf_counter()
    original=read(ROOT/'field-change.json')
    assert original['program']==code('field_change.py','field_fit.py','storage.py')
    assert sha(ROOT/'changes-private.json')==original['sealed']
    log=read(ROOT/'changes-private.json')
    _,states,proof=history()
    assert proof==original['input']
    grids={m:{c:r.reshape(930,10,-1)[:,idx,:].mean(1) for c,r in states.items()}
                for m,idx in GRIDS.items()}
    auto=control_mapping(grids)
    data,summary={},{}
    for m,g in grids.items():
        data[m],summary[m]=paired_strength(g,log[m])
    shared=[len(summary['two'][i]&summary['exclusive'][i]) for i in (0,1)]
    quality=contamination(states)
    report=dict(seed=SEED,within=auto,between=data,shared_with_exclusive=shared,complete_check=quality,
            inference=None,sealed=original['sealed'],program=code('field_control.py'),
            seconds=perf_counter()-start)
    save(ROOT/'field-control.json',report)
    print(auto['pooled'])
    print(shared,quality)
    for m,z in data.items():
        print(m,z['pooled'],[(k,v['first_pass'],v['top1_second'],v['mutual_second']) for k,v in z['pairs'].items()])


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    run()
