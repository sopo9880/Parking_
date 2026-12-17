"""Offline cross-check: binary maximum matching and scalar count arithmetic, no detector calls."""
import csv
from collections import Counter, defaultdict
from math import comb
from statistics import median

from pa_io import ROOT, HERE, WORK, read, save, np
from pa_witness import witness, verify
from pa_predict import forecast
from pa_fresh import FIELDS, earlier
from pa_extend import select_more
from pa_secondary import labels, annotation_sets
from cm_audit import inside, recount, compare
from vr_audit import cardinality
from scipy.optimize import linear_sum_assignment
from score_series import references


def unique():
    old, new = earlier(), verify()
    assert len(old)==1728 and len(new)==612
    assert select_more()==[{k:v for k,v in r.items() if k not in ("base","rf")} for r in new[432:]]
    for k in FIELDS:
        current = {v[k] for v in new}
        assert len(current)==612 and not current.intersection(v[k] for v in old)
    groups = defaultdict(list)
    for r in new:
        groups[r["source"],r["block"]].append(r)
    assert len(groups)==102
    for rows in groups.values():
        assert [r["index"] for r in rows]==list(range(6))
        assert len({r["day"] for r in rows})==1
        assert all(0<r["gap"]<=660 for r in rows[1:])
    return dict(prior=len(old), additions=len(new), checks=len(FIELDS), duplicates=0,
                blocks=len(groups), max_gap=max(v["gap"] for v in new))


def panels(rows,ref,secondary):
    truth = []
    with (ROOT.parent/"sample_ground_truth.csv").open(encoding="utf-8-sig") as csvfile:
        for idx,r in enumerate(csv.DictReader(csvfile)):
            m,s = map(int,r["timestamp"].split(":"))
            assert 60*m+s==10*idx
            truth.append(tuple(int(r[f"cctv{k}_count"]) for k in (1,2,3)))
    assert len(truth)==124
    values = defaultdict(list)
    for t in range(124):
        a = sorted((r for r in rows if r["grid"]==t*20),key=lambda r:r["index"])
        assert len(a)==3
        for arm in a[0]["arms"]:
            values[arm].append(tuple(len(v["arms"][arm]) for v in a))
    offset = [round(median(truth[t][j]-values["B"][t][j] for t in range(30))) for j in range(3)]
    values["Bias"] = [tuple(max(0,x+o) for x,o in zip(arr,offset,strict=True)) for arr in values["B"]]
    values["Median"] = values["R"][:2]+[tuple(median(x) for x in zip(*values["R"][t-2:t+1],strict=True))
                                           for t in range(2,124)]
    for a,v in values.items():
        for result in (ref,secondary):
            if a in result["hold"]:
                recount(v[:30],truth[:30],result["dev"][a])
                recount(v[30:],truth[30:],result["hold"][a])
    _,pts,cam,tests = references()
    # Independent min-cost assignment with private dummies and no per-point output.
    found = defaultdict(Counter)
    n = 0
    for r in rows:
        for name,_,label in tests.get(r["key"],[]):
            if cam[name]!=r["index"] or label!="OCCUPIED":
                continue
            n += 1
            current = pts[str(r["index"]+1)]["points"]
            loc = list(current).index(name)
            target = np.array(list(current.values()))
            for arm,raw in r["arms"].items():
                q = np.array(raw).reshape(-1,6)
                anchors = np.column_stack(((q[:,0]+q[:,2])/2,q[:,3]))*5/9
                gaps = np.linalg.norm(target[:,None]-anchors[None],axis=2)
                h,w = gaps.shape
                for d in (12,20,30):
                    cost = np.hstack((np.where(gaps<=d,gaps,1000*(h+1)),np.full((h,h),100*(h+1))))
                    ii,jj = linear_sum_assignment(cost)
                    found[arm]["near"+str(d)] += int(loc in ii[jj<w])
    assert n==45
    for a,c in found.items():
        for result in (ref,secondary):
            if a in result["points"]:
                compare(c,result["points"][a])
    return dict(series=len(values), splits=2*len(values), points=n,point_tests=len(found)*n*3)


def crosscheck(subject,rows,main,secondary):
    targets = annotation_sets("epfl",rows) if subject=="epfl" else labels(rows)
    total, steps, slots, last = defaultdict(Counter),defaultdict(Counter),defaultdict(list),{}
    n = sizes = 0
    for r in rows:
        unit = r["unit"]
        key = r["source"],r["key"]
        if key not in targets:
            last.pop(unit,None)
            continue
        n += 1
        gt,roi = targets[key]
        tick = {}
        for a,raw in r["arms"].items():
            if subject=="extension" and a=="D":
                continue  # Original delay-only ablation is not part of the W comparison.
            p = inside(raw,roi)
            x,y = len(p),len(gt)
            low, high = [cardinality(p,gt,u) for u in (.50,.75)]
            sizes += 2
            total[a].update(n=1,pred=x,truth=y,ae=abs(x-y),exact=int(x==y),tp=low,tp75=high,
                            joint=int(x==y==low),joint75=int(x==y==high))
            if unit in last:
                z,m = last[unit][a]
                change = y-m
                diff = x-z
                steps[a].update(n=1,stationary=int(not change),changed=int(bool(change)),
                                spurious=int(not change and bool(diff)),
                                correct_delta=int(bool(change) and change==diff),
                                unchanged_prediction=int(bool(change) and not diff),
                                reversed=int(change*diff<0),delta_ae=abs(change-diff))
            tick[a] = (x,y)
            if subject=="epfl":
                slots[r["grid"],a].append((x==y,x==y==low))
        last[unit]=tick
    triples = defaultdict(Counter)
    for (_,a),v in slots.items():
        triples[a].update(n=comb(len(v),3),exact=comb(sum(x for x,_ in v),3),
                          joint=comb(sum(y for _,y in v),3))
    for a,actual in total.items():
        assert a in secondary["scores"] or (main and a in main["scores"])
        for expected in (main,secondary):
            if not expected or a not in expected["scores"]:
                continue
            compare(actual,expected["scores"][a])
            compare(steps[a],expected["transitions"][a])
            if subject=="epfl":
                compare(triples[a],expected["triples"][a])
    return dict(images=n,arm_count=len(total),sparse_tests=sizes)


def run():
    rows = witness()
    w = read(WORK/"w-score.json")
    report = dict(exclusivity=unique())
    for subject in ("site","epfl","fresh","extension"):
        main = None
        if subject!="extension":
            main = read(WORK/(subject+"-score.json"))
            for before,after in zip(forecast(subject),rows[subject],strict=True):
                assert before["key"]==after["key"] and before["index"]==after["index"]
                assert all(after["arms"][a]==x for a,x in before["arms"].items())
        for r in rows[subject]:
            d = r["arms"]
            assert d["W"][:len(d["R"])]==d["R"] and d["V"][:len(d["R"])]==d["R"]
            assert all(x in d["G"] for x in d["W"]) and all(x in d["C"] for x in d["V"])
        if subject=="site":
            report[subject] = panels(rows[subject],main,w[subject])
        else:
            report[subject] = crosscheck(subject,rows[subject],main,w[subject])
    report["mismatches"] = 0
    return report


if __name__=="__main__":
    data = run()
    save(WORK/"crosscheck.json",data,True)
    print(data)
