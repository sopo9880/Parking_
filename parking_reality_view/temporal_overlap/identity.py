"""Numerical, anonymized public-box diagnostics. Never applied as a field ID merger."""
from collections import Counter
from itertools import combinations
from time import perf_counter

import numpy as np
from datasets import encode, wildtrack, synthehicle
from transfer import N, Transfer, dump, normalize


def feature_set(frame):
    p=np.array([item[:2] for item in frame],dtype=float).reshape(-1,2)
    return p,encode(p)


def average(frame):
    return encode([item[:2] for item in frame]).sum(0)


def excess(src,tgt,rotate=False):
    nz=np.flatnonzero((src.sum(1)>0)&(tgt.sum(1)>0))
    if not len(nz):return None
    x=normalize(src[nz])
    y=normalize(tgt[nz])
    if rotate:y=np.roll(y,len(nz)//2,0)
    fit=Transfer.fit(x,y,src[nz].sum(1))
    return fit.matrix-fit.prior


def scores(src,tgt,matrix,sham):
    a,u=src
    b,v=tgt
    dist=-((a[:,None,:]-b[None,:,:])**2).sum(2)
    def predict(m):
        if m is None:return np.zeros_like(dist)
        return (u@m)@v.T
    return dict(geo_naive=dist,shuffled=predict(sham),transfer=predict(matrix))


def winner(m):
    return np.isclose(m,m.max(1,keepdims=True),atol=1e-12,rtol=0.)


def mutual(m,reverse):
    a,b=winner(m),winner(reverse)
    return (a & (a.sum(1,keepdims=True)==1) & (m>1.e-12) &
            (b & (b.sum(1,keepdims=True)==1) & (reverse>1.e-12)).T)


def tally(counts,choices,truth,unseen):
    # Queries with a true simultaneous counterpart and at least one competitor.
    if truth.shape[1]<2:return
    valid=truth.sum(1)==1
    counts['multi_queries']+=len(valid)
    counts['queries']+=int(valid.sum())
    counts['unseen']+=int((valid&unseen).sum())
    counts['uniform']+=float(valid.sum()/truth.shape[1])
    counts['uniform_new']+=float((valid&unseen).sum()/truth.shape[1])
    for name,v in choices.items():
        wins=winner(v)
        credit=(wins&truth).sum(1)/wins.sum(1)
        counts[name]+=float(credit[valid].sum())
        counts[name+'_new']+=float(credit[valid&unseen].sum())


def evaluate_scene(frames,dev_stop,start):
    counts=Counter()
    seen={obj[-1] for frame in frames[:dev_stop] for view in frame for obj in view}
    training=np.array([[average(v) for v in f] for f in frames[:dev_stop]])
    test=frames[start:]
    inputs=[[feature_set(v) for v in f] for f in test]
    # Assignment labels are retained on the scoring side only.
    labels=[[np.array([o[-1] for o in v]) for v in f] for f in test]
    novel=[[np.array([o[-1] not in seen for o in v],bool) for v in f] for f in test]
    for i,j in combinations(range(training.shape[1]),2):
        counts['camera_pairs']+=1
        a,b=training[:,i],training[:,j]
        m,n=excess(a,b),excess(b,a)
        sa,sb=excess(a,b,True),excess(b,a,True)
        for t,f in enumerate(inputs):
            if not len(f[i][0]) or not len(f[j][0]):continue
            fwd=scores(f[i],f[j],m,sa)
            rev=scores(f[j],f[i],n,sb)
            candidates=mutual(fwd['transfer'],rev['transfer'])
            truth=labels[t][i][:,None]==labels[t][j][None,:]
            counts['simultaneous_pair_frames']+=1
            counts['true_pairs']+=int(truth.sum())
            counts['nominations']+=int(candidates.sum())
            counts['correct']+=int((candidates&truth).sum())
            counts['incorrect']+=int((candidates&~truth).sum())
            if not truth.any():
                counts['no_shared_frames']+=1
                counts['no_shared_wrong']+=int(candidates.sum())
                counts['no_shared_triggered']+=int(candidates.any())
            tally(counts,fwd,truth,novel[t][i])
            tally(counts,rev,truth.T,novel[t][j])
    return counts


def report(c):
    def fraction(a,b):
        return c[a]/c[b] if c[b] else None
    return dict(counts=dict(c),
        rank={k:fraction(k,'queries') for k in ['uniform','geo_naive','shuffled','transfer']},
        unseen_rank={k:fraction(k+'_new','unseen') for k in ['uniform','geo_naive','shuffled','transfer']},
        precision=fraction('correct','nominations'),recall=fraction('correct','true_pairs'),
        wrong_fraction=fraction('incorrect','nominations'),
        false_trigger_rate_given_no_share=fraction('no_shared_triggered','no_shared_frames'))


if __name__=='__main__':
    start=perf_counter()
    aggregate={'O':Counter(),'N':Counter()}
    scenes={}
    for name,samples in synthehicle():
        c=evaluate_scene(samples,180,198)
        aggregate[name.split('-')[1]].update(c)
        scenes[name]=report(c)
        print(name,c['correct'],c['nominations'],c['queries'],flush=True)
    aggregate['WILDTRACK']=evaluate_scene(wildtrack(),190,210)
    summary={k:report(c) for k,c in aggregate.items()}
    dump('identity.json',dict(summary=summary,scenes=scenes,seconds=perf_counter()-start))
    for name,r in summary.items():print(name,r['rank'],r['precision'],r['recall'])

