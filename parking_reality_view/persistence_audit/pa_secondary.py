"""Secondary post-seal comparison with independent annotations on the new block only at this step."""
from collections import Counter, defaultdict
from itertools import combinations
from pa_io import WORK, save, read, np
from pa_witness import witness
from pa_public import annotation_sets, filter_roi, stat, ratios, jitter, intervals, match, boxes
from pa_field import point_scores, references, chunk, paired

ARMS = ("R","C","G","T","F","J","V","W")


def field(rows):
    y, refs, camera, tests = references()
    regular = sorted((r for r in rows if r["main"]),key=lambda x:(x["grid"],x["index"]))
    x = {a:np.array([len(r["arms"][a]) for r in regular]).reshape(-1,3) for a in ARMS}
    result = {}
    for name,sl in (("dev",slice(30)),("hold",slice(30,None))):
        result[name] = {a:chunk(v[sl],y[sl],x["R"][sl]) for a,v in x.items()}
    pts = point_scores(rows,refs,camera,tests)
    result["points"] = {a:pts[a] for a in ARMS}
    result["paired"] = paired(x["W"][30:],x["R"][30:],y[30:])
    return result


def labels(rows):
    import pklot
    refs = {}
    for s in pklot.PK_SOURCES:
        ids = {int(r["key"]) for r in rows if r["source"]==s}
        assert len(ids) in (60,144)
        targets = pklot.subset_targets(s,ids)
        for item in pklot.metadata(s):
            if item["id"] in ids:
                x,y,w,h = item["annotationsRectangle"]
                region = np.array([x,y,x+w,y+h])
                gt = np.asarray(targets[item["id"]],float).reshape(-1,4)
                refs[s,str(item["id"])] = filter_roi(gt,region),region
    assert len(refs)==len(rows)
    return refs


def score(subject, rows):
    from op_public import inside
    refs = annotation_sets(subject,rows) if subject=="epfl" else labels(rows)
    sums,trans,prev = defaultdict(Counter),defaultdict(Counter),{}
    parts = defaultdict(lambda:defaultdict(Counter))
    units = defaultdict(lambda:defaultdict(Counter))
    clocks,tri = defaultdict(list),defaultdict(Counter)
    credit = Counter()
    for r in rows:
        unit = r["unit"]
        key = r["source"],r["key"]
        if key not in refs:
            prev.pop(unit,None)
            continue
        gt,roi = refs[key]
        group = r["source"],(r["day"] if subject!="epfl" else unit)
        scores = {}
        for a in ARMS:
            pred = filter_roi(boxes(r["arms"][a]),roi)
            scores[a] = stat(pred,gt)
            sums[a].update(scores[a])
            parts[r["source"]][a].update(scores[a])
            # Use exactly the primary study's paired resampling, now for W vs R.
            if a in ("R","W"):
                units[group]["T" if a=="W" else a].update(scores[a])
            if unit in prev:
                step = jitter(prev[unit][a],scores[a])
                trans[a].update(step)
                if a in ("R","W"):
                    units[group]["T" if a=="W" else a].update({k:step[k] for k in ("spurious","stationary")})
        prev[unit] = scores
        if subject=="epfl":
            clocks[r["grid"]].append(scores)
        base = boxes(r["arms"]["R"])
        _, used = match(filter_roi(base,roi),gt)
        add = filter_roi(boxes(r["arms"]["W"])[len(base):],roi)
        true = len(match(add,np.delete(gt,used,axis=0))[0])
        credit.update(n=len(add),direct=true,gain=scores["W"]["tp"]-scores["R"]["tp"])
    if subject=="epfl":
        for arr in clocks.values():
            for three in combinations(arr,3):
                for a in ARMS:
                    tri[a].update(n=1,exact=int(all(x[a]["exact"] for x in three)),
                                  joint=int(all(x[a]["joint"] for x in three)))
    assert 0<=credit["direct"]<=credit["gain"]<=credit["n"]
    return dict(frames=len(rows),labeled=sums["R"]["n"],scores={a:ratios(v) for a,v in sums.items()},
                transitions=trans,triples=tri,additional=credit,intervals=intervals(units),
                per_source={s:{a:ratios(group[a]) for a in ("R","W","G","F","J")}
                            for s,group in parts.items()} if subject!="epfl" else {})


def run():
    dataset = witness()
    reports = dict(site=field(dataset["site"]))
    for subject in ("epfl","fresh","extension"):
        row = reports[subject] = score(subject,dataset[subject])
        if subject!="extension":
            parent = read(WORK/(subject+"-score.json"))
            for a in ("R","C","G","T"):
                assert row["scores"][a]==parent["scores"][a]
                assert row["transitions"][a]==parent["transitions"][a]
    save(WORK/"w-score.json",reports,True)
    return reports


if __name__=="__main__":
    result = run()
    for a,s in result["site"]["hold"].items():
        v=s["pooled"]
        print(a,v["ae"],s["triple"],v["spurious"],v["exact_change"],result["site"]["points"][a]["near20"])
    print("Site paired",result["site"]["paired"])
    for d in ("epfl","fresh","extension"):
        v = result[d]
        print(d,v["additional"],v["intervals"])
        for a,z in v["scores"].items():
            y=v["transitions"][a]
            print(a,z["ae"],z["f1"],z["f175"],z["joint"],y["spurious"],y["stationary"],
                  y["correct_delta"],y["changed"],v["triples"].get(a,{}))
