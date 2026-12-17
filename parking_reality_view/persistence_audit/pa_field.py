"""Read site counts, sparse points and the blind queue only after the prediction seal."""
from collections import Counter, defaultdict

from pa_io import WORK, OP, history, read, save, raw_frames, np
from pa_predict import forecast
from pa_core import compare, gray, iou, boxes
from field import chunk
from score_series import references


def interval(a):
    return np.round(np.percentile(a,[2.5,50,97.5]),6).tolist()


def paired(v, ref, truth):
    rng = np.random.default_rng(20261217)
    n = len(v)
    start = rng.integers(0, n, (10000, (n+9)//10))
    ids = ((start[:,:,None]+np.arange(10))%n).reshape(len(start),-1)[:,:n]
    # Attribute a transition to its right endpoint, never splice two sampled blocks.
    def cols(x):
        d = np.diff(x,axis=0)
        y = np.diff(truth,axis=0)
        return np.column_stack((abs(x-truth).sum(axis=1), (x==truth).all(axis=1),
                               np.r_[0,((d!=0)&(y==0)).sum(axis=1)]))
    diff = cols(v) - cols(ref)
    dist = diff[ids].sum(axis=1)
    return {k:interval(dist[:,i]) for i,k in enumerate(("ae","triple","spurious"))}


def point_scores(rows, refs, camera, tests):
    from points import assignments
    result, selected = defaultdict(Counter), set()
    for r in rows:
        for point, pts, label in tests.get(r["key"], []):
            j = r["index"]
            if camera[point] != j:
                continue
            assert pts == round(r["tick"],6)
            selected.add(r["key"])
            for a,x in r["arms"].items():
                result[a][label] += 1
                if label != "OCCUPIED":
                    continue
                norm = (boxes(x)[:, :4]/[864,486,864,486]).tolist()
                for radius in (12,20,30):
                    hits,_ = assignments(norm, refs[str(j+1)]["points"],f"bottom{radius}")
                    result[a]["near"+str(radius)] += int(point in hits)
                    if radius==20 and a=="R":
                        found = point in hits
                    if radius==20 and a=="T":
                        result[a]["gain_R"] += int(point in hits and not found)
                        result[a]["loss_R"] += int(point not in hits and found)
    assert selected == set(tests) and len(selected)==42
    assert all(v["OCCUPIED"]==45 for v in result.values())
    return result


def queue():
    """Run independently of human scores: verify structure, never export keys or annotations."""
    from review_queue import SAMPLE, QUEUE, COLUMNS, choose
    sample = read(SAMPLE)
    assert sample == choose()
    expected = [(s,p) for s in range(1,25) for p in range(1,4)]
    forms = []
    for name in ("first","second"):
        form = read(QUEUE/(name+".json"))
        assert [(v["sample"],v["panel"]) for v in form] == expected
        forms.append(dict(n=len(form), blank=sum(all(r[k] is None for k in COLUMNS) for r in form),
                          complete=sum(r["view_complete"] is True for r in form)))
    keys = {s["key"] for s in sample}
    seen = sum(k in keys for (k,_), im in raw_frames("site"))
    assert len(keys)==24 and seen==72
    return dict(times=len(keys), panels=seen, forms=forms,
                strata=Counter(s["group"] for s in sample)), sample


def probe(sample):
    """Post-selection texture diagnostic. A mark turning off is not an observed departure."""
    inp = history("site")
    rows = [r for r in inp if r["grid"] is not None and r["grid"]>=600 and r["grid"]%20==0]
    switched = {r["key"] for r in sample if r["group"]=="switch"}
    imgs = {k:gray(v) for k,v in raw_frames("site")}
    result = {}
    for tag in ("H","P"):
        def selected(v):
            return v["tag"] == "H" if tag=="H" else v["vote"]["P"]
        groups = []
        for i in range(3):
            panels = sorted([r for r in rows if r["index"]==i], key=lambda r:r["grid"])
            points = [v["q"] for r in panels for v in r["offers"] if selected(v)]
            if not points:
                continue
            q = boxes(points)
            size = (iou(q,q)>=.5).sum(axis=1)
            groups.append((int(size.max()), i, q[size.argmax()], panels))
        count,i,q,panels = max(groups, key=lambda g:g[0])
        assert len(panels)==94
        flags = [bool((iou(q[None],boxes([v["q"] for v in r["offers"] if selected(v)]))>=.50).any())
                 for r in panels]
        assert sum(flags) == count
        def pair(a,b):
            assert b==a+1
            x,y = [imgs[panels[z]["key"],i] for z in (a,b)]
            return int(compare(x,y,q))
        vals = Counter(on=sum(flags))
        for j in range(93):
            key = "toggle" if flags[j]!=flags[j+1] else "steady"
            vals[key] += 1
            vals[key+"_similar"] += pair(j,j+1)
        if tag=="P":
            ids = [j for j,r in enumerate(panels) if r["key"] in switched]
            assert len(ids)==12
            for a,b in zip(ids[::2],ids[1::2],strict=True):
                assert flags[a] != flags[b]
                vals["chosen"] += 1
                vals["chosen_similar"] += pair(a,b)
        result[tag] = dict(vals)
    return result


def run():
    rows = forecast("site")
    y, refs, camera, tests = references()
    main = sorted((r for r in rows if r["main"]), key=lambda r:(r["grid"],r["index"]))
    assert [(r["grid"], r["index"]) for r in main] == [(j*20,k) for j in range(124) for k in range(3)]
    counts = {a:np.array([len(r["arms"][a]) for r in main]).reshape(-1,3) for a in main[0]["arms"]}
    counts["Median"] = counts["R"].copy()
    for j in range(2,124):
        counts["Median"][j] = np.median(counts["R"][j-2:j+1],axis=0)
    bias = np.rint(np.median(y[:30]-counts["B"][:30],axis=0)).astype(int)
    counts["Bias"] = np.maximum(counts["B"]+bias,0)
    report = {}
    for group, sl in (("dev",slice(30)), ("hold",slice(30,None))):
        report[group] = {a:chunk(x[sl],y[sl],counts["R"][sl]) for a,x in counts.items()}
    report["points"] = point_scores(rows, refs, camera, tests)
    report["paired"] = paired(counts["T"][30:],counts["R"][30:],y[30:])
    report["review"], sample = queue()
    report["texture"] = probe(sample)
    report["actions"] = dict(eligible=sum(len(r["trace"]["candidates"]) for r in main[90:]),
                             held=sum(r["trace"]["held"] for r in main[90:]),
                             deferred=sum(len(r["trace"]["deferred"]) for r in main[90:]))
    assert [report["hold"][a]["pooled"]["ae"] for a in ("U","B","R","P")] == [217,214,172,209]
    assert report["points"]["R"]["near20"]==39
    return report


if __name__ == "__main__":
    out = run()
    save(WORK/"site-score.json",out,True)
    for a,v in out["hold"].items():
        p = v["pooled"]
        print(a,p["ae"], v["triple"],p["spurious"],p["exact_change"],
              out["points"].get(a,{}).get("near20"),[x["ae"] for x in v["panels"]])
    for k in ("paired","texture","actions","review"):
        print(k,out[k])
