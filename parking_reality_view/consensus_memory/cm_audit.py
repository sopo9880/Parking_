"""Independent arithmetic over local, immutable observations. No model run or retuning."""
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import combinations
from statistics import median
import sys

from vault import OUT, ROOT, PRIOR, read, save, load, verify
import numpy as np
from scipy.optimize import linear_sum_assignment
from vr_audit import cardinality

METHODS = ("U", "N", "Q", "F", "D", "H")


def raw(p):
    u = p["U"]
    d = u if p["D"] is None else p["D"]
    q = p["Q"]
    a, b, held = p["flags"]["q"]
    assert a+b+held == len(q)
    return {"U":u, "N":u+p["N"], "Q":u+q, "F":u+q[:len(q)-held], "D":d, "H":d+p["H"]}


def compare(counter, expected):
    for k, v in counter.items():
        assert v == expected[k], (k, v, expected[k])


def recount(x, y, target):
    rows = Counter()
    overall = Counter()
    panels = [Counter() for _ in range(3)]
    for j, (pred, truth) in enumerate(zip(x, y, strict=True)):
        rows.update(times=1, triple=int(pred == truth), exact_sum=int(sum(pred) == sum(truth)))
        for c, (a, b) in enumerate(zip(pred, truth, strict=True)):
            v = panels[c]
            v.update(n=1, ae=abs(a-b), exact=int(a == b), under=int(a < b), over=int(a > b))
            if j:
                diff, gt = a-x[j-1][c], b-y[j-1][c]
                v.update(steps=1, changed=int(gt != 0), sign=int(diff*gt > 0), delta_ae=abs(diff-gt),
                         exact_change=int(diff == gt != 0), spurious=int(gt == 0 and diff != 0),
                         reversed=int(diff*gt < 0), missed=int(diff == 0 and gt != 0))
    for count, ref in zip(panels, target["panels"], strict=True):
        compare(count, ref)
        overall.update(count)
    compare(overall, target["pooled"])
    compare(rows, target)


def roll(keep, changed, y, target):
    def loss(k):
        return sum(abs(keep[i][j] + changed[(i-k) % 94][j] - keep[(i-k) % 94][j] - y[i][j])
                   for i in range(94) for j in range(3))
    base = loss(0)
    costs = [loss(k) for k in range(1, 94)]
    compare(dict(n=93, actual=base, lo=min(costs), hi=max(costs), median=median(costs),
                 strictly_won=sum(v > base for v in costs), tied=costs.count(base)), target)
    return 93


def points(rows, expected):
    from score_series import references
    _, refs, cameras, tests = references()
    seen, counts = set(), defaultdict(Counter)
    for r in rows:
        for key, _, label in tests.get(r["key"], []):
            seen.add(r["key"])
            if label != "OCCUPIED":
                continue
            index = cameras[key]
            anchors = refs[str(index+1)]["points"]
            idx = list(anchors).index(key)
            points = np.asarray(list(anchors.values()))
            for method, pred in raw(r["panels"][index]).items():
                arr = np.asarray(pred).reshape(-1, 6)
                xy = np.column_stack(((arr[:, 0]+arr[:, 2])/2, arr[:, 3])) * (5/9)
                dist = np.hypot(points[:, None, 0]-xy[:, 0], points[:, None, 1]-xy[:, 1])
                for maxdist in (12, 20, 30):
                    # Dummy columns, prohibitive cost to leave an eligible anchor unassigned.
                    n, m = dist.shape
                    dummy = np.full((n, n), 100*(n+1))
                    cost = np.column_stack((np.where(dist <= maxdist, dist, 1000*(n+1)), dummy))
                    i, j = linear_sum_assignment(cost)
                    counts[method]["near"+str(maxdist)] += int(idx in i[j < m])
    for method, v in counts.items():
        compare(v, expected[method])
    assert seen == set(tests)
    return dict(frames=len(seen), checks=len(counts)*3*45)


def field():
    y = []
    with (ROOT.parent / "sample_ground_truth.csv").open(encoding="utf-8-sig") as f:
        for j, v in enumerate(csv.DictReader(f)):
            m, s = map(int, v["timestamp"].split(":"))
            assert 60*m+s == 10*j
            y.append(tuple(int(v[f"cctv{k}_count"]) for k in range(1, 4)))
    rows = load("cm_site")
    prior = read(OUT/"field.json")
    more = read(OUT/"diagnostic.json")["field"]
    valid = [r for r in rows if r["grid"] is not None]
    assert len(y) == 124 and len(valid) == 2461
    grid = defaultdict(list)
    for t, r in enumerate(valid):
        assert r["grid"] == t
        x = [raw(v) for v in r["panels"]]
        for a in METHODS:
            grid[a].append(tuple(len(p[a]) for p in x))
        grid["Med5"].append(tuple(round(median(col)) for col in zip(*grid["U"][-5:])))
    follow = {}
    for a, obs in grid.items():
        samples = obs[::20]
        follow[a] = samples[30:]
        recount(samples[:30], y[:30], prior["dev"][a])
        recount(samples[30:], y[30:], prior["hold"][a])
        step = [[b-x for b, x in zip(t, s, strict=True)] for t, s in zip(obs[1:], obs[:-1], strict=True)]
        jumps = sum(k != 0 for t in step for k in t)
        back = sum(x != 0 and k == -x for t, s in zip(step[1:], step[:-1], strict=True)
                   for k, x in zip(t, s, strict=True))
        compare(dict(jumps=jumps, returns=back), prior["jitter"][a])
    recount([tuple(x["cold"]) for x in valid[600::20]], y[30:], prior["cold"])
    recount(follow["D"], y[30:], more["R"])
    assert more["witness_accepted"] == more["on_hold"] == 0
    times = sum(roll(follow["U"], follow[a], y[30:], rec) for a, rec in prior["shifts"].items())
    times += roll(follow["D"], follow["H"], y[30:], more["roll_q_only"])
    base = [tuple(u[i]+h[i]-d[i] for i in range(3)) for u, h, d in zip(
        follow["U"], follow["H"], follow["D"], strict=True)]
    times += roll(base, follow["H"], y[30:], more["roll_d_only"])
    return dict(csv_times=124, scheduled=len(valid), area_ticks=2461*3,
                arm_splits=16, rotated=times, points=points(rows, prior["review"]), mismatches=0)


def inside(values, rect):
    if rect is None:
        return np.asarray(values, float).reshape(-1, 6)
    x, y, u, v = rect
    return np.asarray([r for r in values if 2*x <= r[0]+r[2] <= 2*u and
                       2*y <= r[1]+r[3] <= 2*v], float).reshape(-1, 6)


def check_one(pred, gt):
    a, b = [cardinality(pred, gt, t) for t in (.5, .75)]
    n, m = len(pred), len(gt)
    assert b <= a <= min(n, m)
    return dict(n=1, tp=a, tp75=b, pred=n, truth=m, ae=abs(n-m), exact=int(n == m),
                joint=int(n == m == a), joint75=int(n == m == b), wrong_at_exact=int(n == m != a))


def epfl():
    from score_series import labels
    truth = labels()
    ref = read(OUT/"external.json")
    sums = defaultdict(Counter)
    by = defaultdict(lambda: defaultdict(list))
    checks = 0
    for r in load("cm_epfl"):
        if r["key"] not in truth:
            continue
        for arm, values in raw(r["panels"][0]).items():
            v = check_one(inside(values, None), truth[r["key"]])
            checks += 2
            sums[arm].update(v)
            by[arm][r["grid"]].append(v)
    for arm, v in sums.items():
        compare(v, ref["results"]["all"][arm])
        triples = Counter()
        for views in by[arm].values():
            triples.update(n=len(list(combinations(views, 3))))
            for k in ("exact", "joint"):
                valid = sum(x[k] for x in views)
                triples[k] += valid*(valid-1)*(valid-2)//6
        compare(triples, ref["triples"][arm])
    return dict(labeled=649, camera_triples=1798, sparse_matches=checks, mismatches=0)


def distinct():
    import pklot
    old = pklot.load()[0]+read(PRIOR/"heldback.json")
    selected = load("selection")
    fresh = [r for r in selected if r["group"] == "fresh"]
    assert len(old) == 1512
    for key in ("key", "filename", "sha", "pixel"):
        ids = {r[key] for r in fresh}
        assert not ids.intersection({r[key] for r in old}) and len(ids) == 72
    for source in pklot.PK_SOURCES:
        previous = max((r["day"] for r in old if r["source"] == source and r.get("split") == "train"), default="")
        part = [r for r in fresh if r["source"] == source]
        assert len(part) == 24 and min(r["day"] for r in part) > previous
        order = [hashlib.sha256(("CM01/"+source+"/"+r["key"]).encode()).digest() for r in part]
        assert order == sorted(order)
    assert len({verify("noise_"+k)["pixels"] for k in ("B_NMS", "A", "I")} | {verify("witness")["pixels"]}) == 1
    return dict(prior=1512, new=72, shared_id_path_sha_or_pixel=0, mismatches=0)


def public():
    from cm_public import annotations
    from cm_diagnostic import retained
    ref = read(OUT/"stress.json")
    follow = read(OUT/"diagnostic.json")["stress"]
    observations = load("cm_noise")
    rf = load("witness")
    gt = annotations(observations)
    sums = defaultdict(lambda:defaultdict(Counter))
    all_ticks = defaultdict(Counter)
    checks, labelled, supplemental = 0, 0, 0
    for row, witness in zip(observations, rf, strict=True):
        key, g = (row["source"], row["key"]), row["group"]
        last, initial = {}, {}
        for p, r in zip(row["steps"], witness, strict=True):
            q = raw(p)
            for a, v in q.items():
                if a in initial:
                    all_ticks[g][a] += int(initial[a] != len(v))
                initial[a] = len(v)
            if key not in gt:
                continue
            labelled += 1
            target, rect = gt[key]
            if g == "case":
                d, add = retained(p, r)
                q["R"] = [*d, *add]
            for a, v in q.items():
                arr = inside(v, rect)
                matches = check_one(arr, target)
                checks += 2
                if a == "R":
                    supplemental += 2
                if a in last:
                    sums[g][a].update(spurious=int(last[a] != len(arr)))
                last[a] = len(arr)
                sums[g][a].update(matches)
    for g, group in sums.items():
        for arm, values in group.items():
            if arm == "R":
                compare(values, follow["scores"]["all"]["R"])
            else:
                compare(values, ref["results"][g][arm])
                assert all_ticks[g][arm] == ref["all_views"][g][arm]["spurious"]
    assert len(gt) == 124 and labelled == 2604
    return dict(originals=len(observations), labeled=len(gt), labeled_steps=labelled,
                sparse_matches=checks, secondary_included=supplemental, mismatches=0)


if __name__ == "__main__":
    fn = {"field":field, "epfl":epfl, "distinct":distinct, "public":public}
    for key in sys.argv[1:]:
        report = fn[key]()
        save(OUT/("audit_"+key+".json"), report, True)
        print(key, report, flush=True)
