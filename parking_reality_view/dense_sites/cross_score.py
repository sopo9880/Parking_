"""Count a crossover by common opportunities and recheck it with sparse assignment."""
from collections import Counter,defaultdict
from cross_ds import HOME,locked,read,KEYS,variant,sha,need,put,code,roster
from cross_math import CASES,DIFFS,summarize
from data_ds import refs
from evaluate_ds import score
from judge import metrics
from audit_ds import frame,compare,checked,join,TRACE


def replay(part,labels,pack,arm,cut,want):
    memo, solved, tiny = {}, set(),set()
    cams, days, total = defaultdict(Counter),defaultdict(Counter),Counter()
    def add(row,values):
        cams[row["cam"]].update(values)
        days[row["day"]].update(values)
        total.update(values)
    for key,rec in part["frames"].items():
        memo[key],vals = frame(pack[rec["pixel"]],labels[key],arm,cut)
        add(rec,vals)
    for x,y in part["pairs"]:
        a,b=memo[x],memo[y]
        add(part["frames"][y],compare(a,b))
        if a.valid and b.valid:
            for j,i in join(b.cands,a.cands,.3).items():
                tag=a.bound.get(i)
                if tag is not None and tag==b.bound.get(j):
                    solved.add((x,y,tag))
                    if tag in a.small or tag in b.small:
                        tiny.add((x,y,tag))
    checked(total,want["total"])
    for c,v in cams.items():
        checked(v,want["cameras"][c])
    for day,v in zip(sorted(days),want["days"],strict=True):
        checked(days[day],v)
    need(total["hit"]==len(solved) and total["tiny_hit"]==len(tiny), "id mismatch")
    return solved,tiny


def main():
    packets=locked()
    parts={k:p for k,p in roster().items() if k in KEYS}
    labels=refs(parts)
    initial = read(HOME/"counts.json")["data"]
    groups,ids = {},{}
    for method in CASES:
        total,cams,days,all_ids,small=Counter(),{},defaultdict(Counter),set(),set()
        for k in KEYS:
            arm=variant(method,k)
            cut=None if arm=="H" else .5
            part=parts[k]
            row=score(part,labels[k],packets,arm,cut)
            if arm in ("H","D"):
                need(row==initial[k][arm], "baseline changed")
            ok,tiny=replay(part,labels[k],packets,arm,cut,row)
            all_ids.update(ok)
            small.update(tiny)
            total.update(row["total"])
            need(not cams.keys() & row["cameras"].keys(),"camera reused")
            cams.update(row["cameras"])
            names=sorted({v["day"] for v in part["frames"].values()})
            for day,block in zip(names,row["days"],strict=True):
                days[day].update(block)
        need(len(days)==10 and total["neither"]==1951, "opportunity changed")
        groups[method]=dict(total=total,cameras=cams,days=[days[i] for i in sorted(days)])
        ids[method]=dict(all=all_ids,tiny=small)
        print(method,total["hit"],total["pred"],total["tiny_hit"],flush=True)
    swaps = {}
    for a,b in DIFFS:
        swaps[a+"-"+b]={}
        for subset in ("all","tiny"):
            x,y=ids[a][subset],ids[b][subset]
            swaps[a+"-"+b][subset]=dict(retained=len(x&y),gained=len(x-y),lost=len(y-x))
    source = put("cross-counts.json", dict(data=groups,swaps=swaps,seal=sha(HOME/"cross-seal.json"),
                 audit=dict(replay=TRACE,discrepancies=0),code=code("cross_score.py","cross_math.py",
                     "audit_ds.py","evaluate_ds.py","judge.py","layer.py")))
    effects=summarize(groups)
    put("crossover.json",dict(source=source,effects=effects,
        metrics={k:metrics(g["total"]) for k,g in groups.items()}))
    for k,v in effects.items():
        print(k,round(v["diff"],4),v["ci"])


if __name__=="__main__":
    main()
