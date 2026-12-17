"""Public scale comparisons without experimental packages."""
from judge import TEST, aggregate, resamples, quant


def summarize(original,variant,pins,site):
    rows={i:{**original[i],**variant[i]} for i in original}
    arms=list(variant[str(TEST[0])])
    combined={k:{m:aggregate(rows,TEST,k,m) for m in ("M","T")} for k in arms}
    all_tests=[v for sample in pins["records"].values() for z in sample["arms"].values() for v in z["same"]]
    changes={}
    for arm in arms:
        track={}
        for k in (arm,arm[0]):
            track[k]={}
            for i in TEST:
                x=rows[str(i)][k]
                q=x["findings"]["M"]
                track[k][i]=(2*q["hit"],q["pred"]+x["n"])
        def f1(idx,k):
            a,b=zip(*(track[k][i] for i in idx))
            return sum(a)/sum(b)
        vals=sorted(f1(r,arm)-f1(r,arm[0]) for r in resamples())
        changes[arm]=dict(delta=f1(TEST,arm)-f1(TEST,arm[0]),lo=quant(vals,.025),hi=quant(vals,.975))
    checks=dict(all_panels=site["eligible"]==3,identical=site["identical"]==6,
                public=len(all_tests)==96 and all(all_tests),floor=changes["NZ"]["lo"]>=-.03)
    return dict(pooled=combined,changes=changes,tests=len(all_tests),equal=sum(all_tests),
                criteria=checks,passed=all(checks.values()))
