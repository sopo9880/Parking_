"""Check the saved run without loading or calling any neural model."""
from collections import Counter, defaultdict
import csv
from math import comb
from statistics import median
import sys
from op_replay import sealed
from op_inputs import read, save, OUT, ROOT, np
from op_core import ARMS
from cm_audit import inside, recount
from vr_audit import cardinality
from scipy.optimize import linear_sum_assignment


def verify_fields(have, expected):
    for k,v in have.items():
        assert expected[k] == v, (k,v,expected[k])


def rebuild(r):
    adds = r["offers"]
    b = r["base"]
    h, z, mirror, ins, outs, passed = [],[],[],[],[],[]
    replacement = b.copy()
    for v in reversed(adds):
        if v["owner"] is not None:
            replacement[v["owner"]] = v["q"]
    for v in adds:
        q, vote = v["q"], v["vote"]
        if v["tag"] == "H":
            h.append(q)
        if vote["Z"]:
            z.append(q)
        if vote["M"]:
            mirror.append(q)
        if vote["P"]:
            passed.append(q)
            (ins if v["owner"] is not None else outs).append(q)
    assert len(passed) <= len(mirror) <= len(z) <= len(adds)
    return dict(U=r["u"], B=b, H=b+h, All=b+[v["q"] for v in adds],
                Z=b+z, M=b+mirror, In=b+ins, Out=b+outs, P=b+passed, Replace=replacement)


def site():
    with (ROOT.parent/"sample_ground_truth.csv").open(encoding="utf-8-sig") as f:
        y = []
        for i,r in enumerate(csv.DictReader(f)):
            m,s = map(int,r["timestamp"].split(":"))
            assert 60*m+s==10*i
            y.append(tuple(int(r[f"cctv{j}_count"]) for j in (1,2,3)))
    expected = read(OUT/"field-summary.json")
    rows = sealed("site")
    assert len(y) == 124
    series = {a:[] for a in ARMS}
    for g in range(0,2461,20):
        timed = sorted([r for r in rows if r["grid"]==g],key=lambda r:r["index"])
        assert len(timed) == 3
        data = [rebuild(r) for r in timed]
        for a in ARMS:
            series[a].append(tuple(len(o[a]) for o in data))
    offset = [round(median(y[i][k]-series["B"][i][k] for i in range(30))) for k in range(3)]
    assert offset == expected["bias"]
    series["Bias"] = [tuple(max(0,row[k]+offset[k]) for k in range(3)) for row in series["B"]]
    for a,x in series.items():
        recount(x[:30],y[:30],expected["dev"][a])
        recount(x[30:],y[30:],expected["hold"][a])
    for arm in ("P","H"):
        x,b = series[arm][30:],series["B"][30:]
        z = [sum(abs(b[i][q]+x[(i-s)%94][q]-b[(i-s)%94][q]-y[i+30][q])
                 for i in range(94) for q in range(3)) for s in range(94)]
        verify_fields(dict(actual=z[0],lo=min(z[1:]),hi=max(z[1:]),median=median(z[1:]),
                           strictly_won=sum(v>z[0] for v in z[1:]), tied=z[1:].count(z[0]),
                           lost=sum(v<z[0] for v in z[1:])), expected["rolls"][arm])
    from score_series import references
    _, refs, cameras, tests = references()
    rec = defaultdict(Counter)
    for r in rows:
        for key,_,label in tests.get(r["key"],[]):
            if cameras[key] != r["index"] or label != "OCCUPIED":
                continue
            anchors = refs[str(r["index"]+1)]["points"]
            idx = list(anchors).index(key)
            pts = np.array(list(anchors.values()))
            for a,raw in rebuild(r).items():
                b = np.asarray(raw).reshape(-1,6)
                bottom = np.column_stack(((b[:,0]+b[:,2])/2,b[:,3]))*(5/9)
                gap = np.linalg.norm(pts[:,None]-bottom[None],axis=2)
                n, m = gap.shape
                for d in (12,20,30):
                    cost = np.hstack((np.where(gap<=d,gap,1000*(n+1)), np.full((n,n),100*(n+1))))
                    ii,jj = linear_sum_assignment(cost)
                    rec[a]["near"+str(d)] += int(idx in ii[jj<m])
    for a,obs in rec.items():
        verify_fields(obs,expected["points"][a])
    assert len(rec)==10
    return dict(n=len(y), splits=2*len(series), cyclic_offsets=186, positive_checks=len(rec)*45*3,
                discrepancies=0)


def annotated(domain):
    expected = read(OUT/(domain+"-summary.json"))
    if domain == "transfer":
        from op_replay import frozen
        from op_extra import fresh_labels
        rows = frozen()
        refs = fresh_labels(rows)
        expected = expected["parts"]
    else:
        from op_public import annotation_sets
        rows = sealed(domain)
        refs = annotation_sets(domain,rows)
    totals = defaultdict(lambda:defaultdict(Counter))
    groups = defaultdict(lambda:defaultdict(list))
    checks = covered = 0
    for r in rows:
        k = r["source"],r["key"]
        if k not in refs:
            continue
        covered += 1
        group = r["source"]
        if domain == "static":
            group += "_"+r["group"]
        if domain == "noise":
            group = r["group"]
        gt,rect = refs[k]
        cache = {}
        for a,raw in rebuild(r).items():
            pred = inside(raw,rect)
            # Reuse the same sparse match only for byte-identical arrays in this image.
            signature = pred.tobytes()
            if signature not in cache:
                cache[signature] = [cardinality(pred,gt,t) for t in (.50,.75)]
                checks += 2
            u,v = cache[signature]
            m,n = len(pred),len(gt)
            obs = dict(n=1, truth=n, pred=m, tp=u, tp75=v, exact=int(m==n),
                       joint=int(m==n==u),joint75=int(m==n==v),ae=abs(m-n))
            totals[group][a].update(obs)
            if domain == "epfl":
                groups[a][r["grid"]].append(obs)
    for group,arms in totals.items():
        assert set(arms)==set(ARMS)
        for a,v in arms.items():
            verify_fields(v,expected[group]["scores"][a])
    assert set(totals)==set(expected)
    if domain=="epfl":
        for a,ticks in groups.items():
            numbers = Counter()
            for views in ticks.values():
                numbers["n"] += comb(len(views),3)
                for name in ("exact","joint"):
                    numbers[name] += comb(sum(v[name] for v in views),3)
            verify_fields(numbers,expected["epfl"]["triples"][a])
    return dict(frames=covered, comparison_cells=covered*len(ARMS)*2,
                sparse_calls=checks,discrepancies=0)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        stats = site() if name=="field" else annotated(name)
        save(OUT/("audit-"+name+".json"),stats,True)
        print(name,stats,flush=True)
