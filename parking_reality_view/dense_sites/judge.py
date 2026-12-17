"""Predeclared selection and public decision math (NumPy only for block bootstrap)."""
from fractions import Fraction

ARMS = ("H","R","D")
RANGES = ("V","S","U")
SEED = 731729
BOOT = 20000


def learn(grid):
    has_pairs = min(row["neither"] for row in grid)>=30
    def quality(d):
        if has_pairs:
            k,p,n = d["hit"],d["pred"],d["neither"]
        else:
            k,p,n = d["added_ok"],d["added"],d["gt"]-d["correct"]
        return Fraction(5*k,4*p+n) if (p or n) else Fraction(0)
    best = max(grid,key=lambda v:(quality(v),v["cut"]))
    return dict(cut=best["cut"],target="links" if has_pairs else "positions",f05=float(quality(best)))


def ratio(t,n):
    return t/n if n else None


def quality(k,p,n):
    return dict(hit=k,predicted=p,possible=n,precision=ratio(k,p),recall=ratio(k,n),
                f1=ratio(2*k,p+n))


def metrics(row):
    out = {}
    out["base"] = quality(row["correct"], row["obs"],row["gt"])
    out["single"] = quality(row["single_ok"],row["single"], row["gt"])
    out["additional"] = quality(row["added_ok"],row["added"],row["gt"]-row["correct"])
    out["cumulative"] = quality(row["correct"]+row["added_ok"],row["obs"]+row["added"],row["gt"])
    out["link"] = quality(row["hit"],row["pred"],row["neither"])
    out["tiny"] = ratio(row["tiny_hit"],row["tiny_neither"])
    for d in ("in","out"):
        ref = row[d+"_gt"]
        b,p = (quality(row[d+"_"+k+"_tp"],row[d+"_"+k+"_pred"],ref) for k in ("b","d"))
        lost,gained = row[d+"_lost"],row[d+"_gained"]
        delta = (p["predicted"]-p["hit"]) - (b["predicted"]-b["hit"])
        out[d] = dict(base=b,new=p,lost=lost,gained=gained,loss=ratio(lost,ref),extra_false=delta,
                      enough=ref>=20,safe=(ref>=20 and lost*100<=ref and delta<=0))
    return out


def blocks(series):
    import numpy as np
    rng = np.random.default_rng(SEED)
    n = len(series["D"]["days"])
    ids = rng.integers(0,n,(BOOT,n))
    draws = {}
    for k in ARMS:
        rows = series[k]["days"]
        def pooled(name):
            return np.array([r[name] for r in rows],dtype=np.int64)[ids].sum(1)
        def rate(t,b):
            return np.divide(t,b,out=np.full(BOOT,np.nan),where=b>0)
        hit,pred,gt = [pooled(x) for x in ("hit","pred","neither")]
        draws[k] = rate(2*hit,pred+gt)
    def summary(x):
        usable = x[np.isfinite(x)]
        low,high = np.percentile(usable,(2.5,97.5)).tolist() if len(usable) else (None,None)
        return dict(low=low,high=high,n=len(usable))
    return {**{k:summary(v) for k,v in draws.items()},
            **{"D-"+k:summary(draws["D"]-draws[k]) for k in ("H","R")},
            "D-precision":summary(rate(hit,pred)), "D-recall":summary(rate(hit,gt))}


def decisions(all_counts, intervals):
    by = {part:{arm:metrics(data["total"]) for arm,data in tab.items()}
          for part,tab in all_counts.items()}
    v = by["V"]
    d = v["D"]["link"]
    met = dict(opportunities=d["possible"]>=100,precision=(d["precision"] or 0)>=.80,
               recall=(d["recall"] or 0)>=.20)
    for k in ("H","R"):
        gain = None if d["f1"] is None or v[k]["link"]["f1"] is None else d["f1"]-v[k]["link"]["f1"]
        met["gain_"+k] = gain is not None and gain>=.03
        lo = intervals["V"]["D-"+k]["low"]
        met["lower_"+k] = lo is not None and lo>0
    cameras = {p:{cam:{a:metrics(t)[a] for a in ("in","out")}
                  for cam,t in table["D"]["cameras"].items()} for p,table in all_counts.items()}
    checks = [v for group in cameras.values() for row in group.values() for v in row.values()]
    n = sum(v["safe"] for v in checks)
    return dict(metrics=by,intervals=intervals, A=dict(gates=met,passed=all(met.values())),
                B=dict(cameras=cameras,n=len(checks),enough=sum(v["enough"] for v in checks),
                       safe=n,passed=(n==len(checks) and n==20)))
