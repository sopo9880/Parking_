"""Public arithmetic: no model, image, annotation, network or numerical package needed for gates."""
from math import isfinite

LOC = ('H','I','J','P','L','A')
CHANGE = ('B','C','S','R','T','N')
GROUPS = ('pucpr','ufpr04','ufpr05','cnr')
PRIMARY = ('pucpr','ufpr05')
TASK = ('in','out','loc')
BOOT = 20000
SEED = 121737


def ratio(n,d):
    return n/d if d else None


def f1(row,key='hit'):
    return ratio(2*row[key],row['gt']+row['pred'])


def delta(table,x,y):
    return f1(table[x])-f1(table[y])


def tiny(row):
    return ratio(row['tiny_hit'],row['tiny_gt'])


def precision(row):
    return ratio(row['hit'],row['pred'])


def gates(groups,ci):
    tests={}
    for g in PRIMARY:
        loc=groups[g]['loc']
        f=groups[g]['in']
        r=groups[g]['out']
        tests[g]=dict(
            min_gain=min(delta(f,'T',a) for a in ('B','C'))>=.02,
            both_lowers_positive=all(ci[g]['in'][a]['lower']>0 for a in ('B','C')),
            reverse_safety=min(delta(r,'T',a) for a in ('B','C'))>=-.02,
            n_tiny=loc['I']['tiny_gt']>=100,
            small_gain=bool(tiny(loc['I']) is not None and tiny(loc['A'])-tiny(loc['I'])>=.02),
            precision_safety=precision(loc['A'])-precision(loc['I'])>=-.01)
    safety=min(delta(groups['cnr']['in'],'T',a) for a in ('B','C'))>=-.02
    return dict(appearance=safety and all(t[k] for t in tests.values()
                for k in ('min_gain','both_lowers_positive','reverse_safety')),
                tiny=all(t[k] for t in tests.values() for k in ('n_tiny','small_gain','precision_safety')),
                cnr_safety=safety,per_group=tests)


def intervals(by_day):
    """Same resampled dates for each arm. If no events occur, omit and count those replicates."""
    import numpy as np
    rng=np.random.default_rng(SEED)
    result={}
    for g in GROUPS:
        days=by_day[g]
        sample=rng.integers(0,len(days),(BOOT,len(days)))
        out=result[g]={}
        for op in ('in','out'):
            out[op]={}
            def get(a):
                m=np.array([d[op][a] for d in days],float)
                s=m[sample].sum(1)
                return np.divide(2*s[:,0],s[:,1]+s[:,2],out=np.full(BOOT,np.nan),where=(s[:,1]+s[:,2])>0)
            for a in ('B','C'):
                diff=get('T')-get(a)
                good=np.isfinite(diff)
                lo,hi=np.percentile(diff[good],(2.5,97.5))
                out[op][a]=dict(lower=float(lo),upper=float(hi),valid=int(good.sum()))
    return result
