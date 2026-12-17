"""Portable aggregation; all resampling stays paired across simultaneous views."""
from itertools import product
from collections import Counter
from data_lm import AM, PM, DEV, TEST

MAIN=("N","B","C")
GROUPS=("new","initial","linked","near","medium","far","horizontal","vertical","static")
MAPS=("Z","S","A","P","D","C","L","H","B","E","F","G")


def ratio(a,b):
    return a/b if b else None


def quant(seq,p):
    if not seq:
        return None
    x=sorted(seq)
    j=(len(x)-1)*p
    k=int(j)
    return x[k]+(x[min(len(x)-1,k+1)]-x[k])*(j-k)


def fixed(group):
    return list(product(*([AM]*3+[PM]*3))) if group==TEST else []


def metric(rows):
    pooled={k:sum(v[k] for v in rows) for k in rows[0] if k!="hist"}
    q=pooled
    q["coverage"]=ratio(q["finite"],q["n"])
    if "hit" in q:
        q["rate"]=ratio(q["hit"],q["n"])
        q["tight_rate"]=ratio(q["tight"],q["n"])
    q["large_rate"]=ratio(q["large"],q["n"])
    if "hist" in rows[0]:
        hist=Counter()
        for r in rows:
            hist.update(r["hist"])
        if sum(hist.values())!=q["finite"]:
            raise ValueError("incomplete histogram")
        for pct in (50,90):
            c=0
            q["p"+str(pct)]=None
            if q["finite"]:
                for index in sorted(hist,key=int):
                    c+=hist[index]
                    if c*100>=pct*q["finite"]:
                        q["p"+str(pct)]=int(index)/200
                        break
    return q


def behavior(rows,key):
    n=sum(a["behavior"]["n"] for a in rows)
    vals=[a["behavior"]["methods"][key] for a in rows]
    out={k:sum(v[k] for v in vals) for k in ["hit","pred","mixed","strict_hits","unknown"]}
    h,p=out["hit"],out["pred"]
    out.update(n=n,precision=ratio(h,p),recall=ratio(h,n),f1=ratio(2*h,p+n),
               extra=p-h,miss=n-h,strict=ratio(2*out["strict_hits"],p+n),
               ambiguous=sum(v["samples"]["ambiguous"] for v in vals))
    return out


def combine(rows):
    geo={m:{g:metric([s["distances"][m][g] for s in rows]) for g in GROUPS}
         for m in MAPS}
    action={m:behavior(rows,m) for m in rows[0]["behavior"]["methods"]}
    return {"geometry":geo,"action":action}


def difference(terms):
    # One entry per physical scene. Each contains both methods' numerators/denominators.
    def value(ids):
        a,b,c,d=map(sum,zip(*(terms[k] for k in ids)))
        return a/b-c/d if b and d else None
    actual=value(TEST)
    draws=[value(x) for x in fixed(TEST)]
    omit=[value([h for h in TEST if h!=i]) for i in TEST]
    scene=[value([i]) for i in TEST]
    valid=[v for v in draws if v is not None]
    return dict(delta=actual,lo=quant(valid,.025),hi=quant(valid,.975),valid=len(valid),
                min_loo=min(omit) if None not in omit else None,
                max_loo=max(omit) if None not in omit else None,
                wins=sum(v is not None and v>0 for v in scene),ties=scene.count(0.))


def all_results(records,stage):
    dev=stage=="dev"
    scenes=DEV if dev else TEST
    views=("A",) if dev else MAIN
    if set(records)!=set(map(str,scenes)):
        raise ValueError("scene mismatch")
    def gather(which,lenses):
        return [records[str(i)][v] for i in which for v in lenses]
    pool=combine(gather(scenes,views))
    by_view={v:combine(gather(scenes,[v])) for v in records[str(scenes[0])]}
    # Counts are unique within each scene. No pooling of lenses to inflate opportunity.
    scopes=[records[str(i)][views[0]]["scope"] for i in scenes]
    for i,s in zip(scenes,scopes):
        for v in views:
            other=records[str(i)][v]["scope"]
            if not all(s[k]==other[k] for k in ("opportunities","eligible","tracks")):
                raise ValueError("mismatched view opportunities")
    summary={k:sum(v[k] for v in scopes) for k in ("opportunities","eligible","tracks")}
    out=dict(scope=summary,pooled=pool,by_view=by_view)
    if dev:
        return out
    pairs={}
    for m in MAPS:
        if m=="P":
            continue
        terms={}
        for i in scenes:
            batch=gather([i],views)
            def success(k):
                return tuple(sum(x["distances"][k]["new"][c] for x in batch) for c in ("hit","n"))
            terms[i]=success("P")+success(m)
        pairs[m]=difference(terms)
    compare={}
    for a in pool["action"]:
        if not a.startswith("P_"):
            continue
        for key in ("raw","S","Z","A","G"):
            b=key+"_"+a.split("_")[1]
            terms={}
            for i in scenes:
                def hits(m):
                    r=behavior(gather([i],views),m)
                    return 2*r["hit"],r["pred"]+r["n"]
                terms[i]=hits(a)+hits(b)
            compare[b]=difference(terms)
    def gte(v,cut):
        return v is not None and v>=cut
    def above(v):
        return v is not None and v>0
    p=pool["geometry"]["P"]["new"]
    tests=dict(each=all(s["eligible"]>=20 for s in scopes),
               windows=summary["eligible"]>=500,vehicles=summary["tracks"]>=25,
               coverage=gte(p["coverage"],.99),absolute=gte(p["rate"],.85),
               every_view=all(gte(by_view[v]["geometry"]["P"]["new"]["rate"],.8) for v in MAIN))
    for m in ("S","A"):
        q=pairs[m]
        tests["gain_"+m]=gte(q["delta"],.05)
        tests["lower_"+m]=q["valid"]==729 and above(q["lo"])
        tests["loo_"+m]=above(q["min_loo"])
    q=compare["raw_T"]
    action=dict(gain=gte(q["delta"],.03),lower=q["valid"]==729 and above(q["lo"]))
    for field in ("precision","recall"):
        a,b=(pool["action"][x+"_T"][field] for x in ("P","raw"))
        action[field]=a is not None and b is not None and a-b>=-.03
    out.update(delta=pairs,action_delta=compare,
               decision=dict(geometric=all(tests.values()),transfer=all(action.values()),
                             primary=tests,secondary=action))
    return out
