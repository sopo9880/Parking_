"""MS01 public inference summaries; deliberately runs with the Python standard library."""
import itertools, random, statistics, math, json
from collections import Counter
from sources import REPORT, read, write, store

AM=(12,13,14,16,18,20)
PM=(22,23,26,27,29,30)
TEST=AM+PM
DEV=(1,2,10,11)


def ratio(a,b):
    return a/b if b else None


def metrics(h,p,n):
    return dict(hit=h,pred=p,n=n,precision=ratio(h,p),recall=ratio(h,n),f1=ratio(2*h,p+n),
                fp=p-h,miss=n-h)


def total(rows,key):
    return sum(r[key] for r in rows)


def pool(rows,key):
    return {k:sum(v[key][k] for v in rows) for k in rows[0][key]}


def aggregate(counts,scenes,arm,method):
    data=[counts[str(i)][arm] for i in scenes]
    q=[v["findings"][method] for v in data]
    n=total(data,"n")
    ret=metrics(total(q,"hit"),total(q,"pred"),n)
    ret.update({k:total(data,k) for k in ("observations","covered","rev","fwd","static","uncertain",
                 "obstacles","tracks","links","switches","cars","frames")})
    ret.update({k:total(q,k) for k in ("unknown","withheld","suppressed","false_forward","mixed",
                 "strict_hits","in_episodes","missed_observations")})
    for key in ("fp_class","samples"):
        ret[key]=pool(q,key)
    for key in ("by_source","history","duration"):
        ret[key]={k:[sum(v[key][k][j] for v in q) for j in range(2)] for k in q[0][key]}
    ret["strict_f1"]=ratio(2*ret["strict_hits"],ret["pred"]+n)
    ret["point_score"]=metrics(ret["samples"]["hit"],sum(ret["samples"].values()),ret["rev"])
    delay=sorted(int(k) for v in q for k,m in v["lag_hist"].items() for _ in range(m))
    ret["onset"]=dict(median_tick=statistics.median(delay) if delay else None,
                      median_abs_tick=statistics.median(map(abs,delay)) if delay else None,
                      within_1s=sum(abs(z)<=5 for z in delay),prior=sum(z<0 for z in delay))
    return ret


def quant(a,p):
    if not a:
        return None
    f=(len(a)-1)*p
    i=int(f)
    return a[i]+(a[min(i+1,len(a)-1)]-a[i])*(f-i)


def resamples(blocks=False):
    if not blocks:
        rng=random.Random(41273)
        for j in range(20000):
            yield rng.choices(AM,k=len(AM))+rng.choices(PM,k=len(PM))
    else:
        # All 3^6 ordered resamples of neighboring pairs, keeping AM/PM counts.
        grouped=[list(zip(x[::2],x[1::2])) for x in (AM,PM)]
        for choice in itertools.product(range(3),repeat=6):
            yield [i for j,h in enumerate(choice) for i in grouped[j//3][h]]


def comparison(counts,arm="N",blocks=False):
    methods=list(counts[str(TEST[0])][arm]["findings"])
    sampled={m:[] for m in methods if m!="M"}
    n={i:counts[str(i)][arm]["n"] for i in TEST}
    rows={i:counts[str(i)][arm]["findings"] for i in TEST}
    fixed={m:{i:(rows[i][m]["hit"],rows[i][m]["pred"]+n[i]) for i in TEST} for m in methods}
    def draw(index):
        scores={}
        for m,d in fixed.items():
            h=den=0
            for i in index:
                a,b=d[i]
                h+=a
                den+=b
            scores[m]=ratio(2*h,den)
        return {k:scores["M"]-v if v is not None and scores["M"] is not None else None
                for k,v in scores.items() if k!="M"}
    point=draw(TEST)
    for idx in resamples(blocks):
        for m,v in draw(idx).items():
            if v is not None:
                sampled[m].append(v)
    leave=[draw([k for k in TEST if k!=i]) for i in TEST]
    each=[draw([i]) for i in TEST]
    out={}
    for m,values in sampled.items():
        values.sort()
        loo=[v[m] for v in leave if v[m] is not None]
        delta=[v[m] for v in each if v[m] is not None]
        out[m]=dict(delta=point[m],lo=quant(values,.025),hi=quant(values,.975),valid=len(values),
                    min_loo=min(loo,default=None),max_loo=max(loo,default=None),
                    wins=sum(x>0 for x in delta),ties=sum(x==0 for x in delta),trials=len(delta))
    return out


def assess(counts):
    scenes=TEST if set(counts)==set(map(str,TEST)) else DEV
    if set(counts)!=set(map(str,scenes)):
        raise ValueError("wrong scene IDs")
    conditions=counts[str(scenes[0])]
    combined={a:{m:aggregate(counts,scenes,a,m) for m in row["findings"]}
              for a,row in conditions.items()}
    if scenes==DEV:
        return {"pooled":combined}
    part={label:{arm:{m:aggregate(counts,unit,arm,m) for m in ("C","T","M","T8","TM")}
                 for arm in ("N","S")} for unit,label in ((AM,"am"),(PM,"pm"))}
    x=combined["N"]["M"]
    cmp=comparison(counts)
    def geq(z,t):
        return z is not None and z>=t
    require=dict(events=x["n"]>=100,precision=geq(x["precision"],.8),recall=geq(x["recall"],.6))
    for side in ("am","pm"):
        require["precision_"+side]=geq(part[side]["N"]["M"]["precision"],.75)
    for m in ("C","T"):
        require["gain_"+m]=geq(cmp[m]["delta"],.05)
        require["lower_"+m]=cmp[m]["lo"] is not None and cmp[m]["lo"]>0
    return dict(pooled=combined,comparison=cmp,blocks=comparison(counts,blocks=True),
                stressed=comparison(counts,"S"),parts=part,criteria=require,passed=all(require.values()))


if __name__=="__main__":
    for phase in ["dev","test"]:
        data=read(store()/f"{phase}-counts.json")
        summary=assess(data)
        write(store()/f"{phase}-results.json",summary)
        print(phase,summary.get("criteria"))
