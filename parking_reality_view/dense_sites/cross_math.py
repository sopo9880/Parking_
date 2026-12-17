"""Paired camera and date comparisons defined before crossover scoring."""
from collections import Counter
import statistics

CASES = ("H","seen","held","seen75","held75")
DIFFS = (("seen","held"),("seen75","held75"),("seen75","seen"),("held75","held"),
         ("seen","H"),("held","H"),("seen75","H"),("held75","H"))


def f1(counts):
    denominator = counts["pred"]+counts["neither"]
    return 2*counts["hit"]/denominator if denominator else None


def summarize(rows,bootstrap=True):
    totals = {arm:data["total"] for arm,data in rows.items()}
    effects = {}
    for a,b in DIFFS:
        cams = sorted(rows[a]["cameras"])
        def score(k,c):
            return f1(rows[k]["cameras"][c])
        by = {c:score(a,c)-score(b,c) for c in cams}
        without = {}
        for c in cams:
            aa=Counter(totals[a])
            bb=Counter(totals[b])
            aa.subtract(rows[a]["cameras"][c])
            bb.subtract(rows[b]["cameras"][c])
            without[c] = f1(aa)-f1(bb)
        effects[a+"-"+b] = dict(diff=f1(totals[a])-f1(totals[b]),
            by_camera=by,mean_camera=statistics.mean(by.values()),positive=sum(v>0 for v in by.values()),
            leave_one=without)
    if bootstrap:
        import numpy as np
        rng = np.random.default_rng(731729)
        n = len(rows["seen"]["days"])
        ids = rng.integers(0,n,size=(20000,n))
        draws = {}
        for arm in CASES:
            def pool(k):
                return np.asarray([c[k] for c in rows[arm]["days"]],np.int64)[ids].sum(1)
            base = pool("pred")+pool("neither")
            draws[arm] = np.divide(2.*pool("hit"),base,out=np.full(len(ids),np.nan),where=base>0)
        for a,b in DIFFS:
            diff = draws[a]-draws[b]
            good = diff[np.isfinite(diff)]
            lo,hi = np.percentile(good,[2.5,97.5])
            effects[a+"-"+b]["ci"] = dict(low=float(lo),high=float(hi),n=len(good))
    return effects
